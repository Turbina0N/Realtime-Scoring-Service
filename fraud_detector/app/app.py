import json
import logging
import os
import sys
from datetime import datetime, timezone

import pandas as pd
from confluent_kafka import Consumer
from confluent_kafka import Producer
from prometheus_client import Counter, Gauge, Histogram, Summary, start_http_server

sys.path.append(os.path.abspath('./src'))  # noqa: PTH100
from preprocessing import load_artifacts
from preprocessing import transform_test
from scorer import get_scorer
from scorer import make_pred


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Set kafka configuration file
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TRANSACTIONS_TOPIC = os.getenv("KAFKA_TRANSACTIONS_TOPIC", "transactions")
SCORING_TOPIC = os.getenv("KAFKA_SCORING_TOPIC", "scores")
FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))

# Определяем метрики
PROCESSING_TIME = Summary('transaction_processing_seconds', 'Время обработки транзакции')
TRANSACTION_COUNT = Counter('transactions_total', 'Общее количество обработанных транзакций')

# Создаем более детальную гистограмму для распределения скоров
# Используем линейные бакеты с шагом 0.02 от 0 до 1 (50 бакетов)
FRAUD_SCORE = Histogram('fraud_score', 'Распределение скоров мошенничества',
                       buckets=[i/50.0 for i in range(51)])  # [0.0, 0.02, 0.04, ..., 0.98, 1.0]

FRAUD_RATIO = Gauge('fraud_ratio', 'Соотношение мошеннических транзакций к общему числу')


def _extract_filter_fields(raw_row: dict) -> tuple[str, str, str]:
    # Маппинг под текущий датасет:
    # us_state <- location, merch <- host_name, cat_id <- type_house
    us_state = str(raw_row.get("us_state") or raw_row.get("location") or raw_row.get("location_cluster") or "unknown")
    merch = str(raw_row.get("merch") or raw_row.get("host_name") or "unknown")
    cat_id = str(raw_row.get("cat_id") or raw_row.get("type_house") or "unknown")
    return us_state, merch, cat_id


class ProcessingService:
    def __init__(self):
        self.consumer_config = {
            'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
            'group.id': 'ml-scorer',
            'auto.offset.reset': 'earliest',
        }
        self.producer_config = {
            'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
        }
        self.consumer = Consumer(self.consumer_config)
        self.consumer.subscribe([TRANSACTIONS_TOPIC])
        self.producer = Producer(self.producer_config)
        self.artifacts = load_artifacts()
        get_scorer()
        
        # Счетчики для метрик
        self.total_transactions = 0
        self.fraud_transactions = 0
        
        # Запуск HTTP-сервера для Prometheus
        start_http_server(8000)
        logger.info("Prometheus метрики доступны на порту 8000")

    @PROCESSING_TIME.time()
    def process_message(self, msg): # обработка одной строки
        try:
            # Десериализация JSON
            data = json.loads(msg.value().decode('utf-8'))

            # Извлекаем ID и данные
            transaction_id = data['transaction_id']
            event_time = data.get('event_time')
            raw_row = data['data']
            input_df = pd.DataFrame([raw_row])

            # Препроцессинг и предсказание
            x_lgb, x_cb = transform_test(input_df, self.artifacts)
            y_proba = make_pred(x_lgb, x_cb)
            score = float(y_proba[0])
            fraud_flag = int(score > FRAUD_THRESHOLD)
            us_state, merch, cat_id = _extract_filter_fields(raw_row)
            processed_at = datetime.now(timezone.utc).isoformat()

            # Обновляем метрики
            TRANSACTION_COUNT.inc()
            FRAUD_SCORE.observe(score)
            
            self.total_transactions += 1
            if fraud_flag == 1:
                self.fraud_transactions += 1
            
            # Обновляем соотношение мошеннических транзакций
            if self.total_transactions > 0:
                FRAUD_RATIO.set(self.fraud_transactions / self.total_transactions)

            result = {
                "transaction_id": transaction_id,
                "score": score,
                "fraud_flag": fraud_flag,
                "us_state": us_state,
                "merch": merch,
                "cat_id": cat_id,
                "event_time": event_time,
                "processed_at": processed_at,
            }

            # Отправка результата в топик scoring
            self.producer.produce(
                SCORING_TOPIC,
                value=json.dumps(result).encode("utf-8"),
            )
            self.producer.flush()
            return True
        except Exception as e:
            logger.exception(f"Error processing message: {e}")
            return False

    def process_messages(self):
        while True:
            msg = self.consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                logger.error(f"Kafka error: {msg.error()}")
                continue
            
            self.process_message(msg)


if __name__ == "__main__":
    logger.info('Starting Kafka ML scoring service...')
    service = ProcessingService()
    try:
        service.process_messages()
    except KeyboardInterrupt:
        logger.info('Service stopped by user')