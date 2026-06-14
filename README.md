# MLOps HW2: Realtime Scoring Service

Проект реализует потоковый сервис скоринга (inference-only) на базе Kafka и Docker Compose:

`Streamlit UI -> Kafka (transactions) -> fraud_detector -> Kafka (scores) -> scoring_writer -> PostgreSQL`

Дополнительно подключены Prometheus и Grafana для визуализации метрик и аналитики.

## Цель работы

- Перенести batch-логику из HW1 в потоковый режим.
- Выполнять препроцессинг и скоринг внутри контейнера.
- Сохранять результаты в PostgreSQL.
- Проверять работу через UI и дашборд Grafana.

## Что реализовано

- чтение транзакций из топика `transactions`;
- препроцессинг и CPU-inference модели;
- отправка результата в топик `scores`;
- сервис-запись в PostgreSQL таблицу `scores`;
- UI:
  - загрузка CSV;
  - отправка данных в Kafka;
  - отображение 10 последних fraud-транзакций;
  - гистограмма скоров по последним 100 транзакциям;
- Grafana dashboard:
  - фильтры по `us_state` и `merch`;
  - плотность распределения скоров;
  - TPS;
  - barplot средней доли fraud по `cat_id` (последние 1000 записей).

## Важный маппинг под используемый датасет

В текущем CSV отсутствуют колонки `us_state`, `merch`, `cat_id`, поэтому используется явный маппинг:

- `us_state <- location`
- `merch <- host_name`
- `cat_id <- type_house`

Этот маппинг применяется при записи результата и используется в Grafana-фильтрах.

## Архитектура сервисов

- `zookeeper`, `kafka`, `kafka-setup`, `kafka-ui`
- `fraud_detector` — consumer из `transactions`, preprocessing + scoring, producer в `scores`
- `scoring_writer` — consumer из `scores`, запись в PostgreSQL
- `postgres` — витрина результатов
- `interface` — Streamlit UI
- `prometheus`, `grafana`, `node-exporter`

## Формат сообщений

### Топик `transactions`

```json
{
  "transaction_id": "uuid",
  "event_time": "2026-06-14T11:00:00Z",
  "data": {
    "...": "CSV row"
  }
}
```

### Топик `scores`

```json
{
  "transaction_id": "uuid",
  "score": 0.73,
  "fraud_flag": 1,
  "us_state": "Brooklyn",
  "merch": "Alice",
  "cat_id": "Private room",
  "event_time": "2026-06-14T11:00:00Z",
  "processed_at": "2026-06-14T11:00:01Z"
}
```

## Схема таблицы PostgreSQL

Таблица `scores`:

- `transaction_id TEXT`
- `score FLOAT`
- `fraud_flag INT`
- `us_state TEXT`
- `merch TEXT`
- `cat_id TEXT`
- `event_time TIMESTAMPTZ`
- `processed_at TIMESTAMPTZ`
- `created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP`

## Быстрый запуск

### 1. Подготовка

```bash
cp .env.example .env
```

### 2. Сборка и запуск

```bash
docker compose up --build -d
```

### 3. Доступные сервисы

- Streamlit UI: [http://localhost:8501](http://localhost:8501)
- Kafka UI: [http://localhost:8080](http://localhost:8080)
- Prometheus: [http://localhost:9090](http://localhost:9090)
- Grafana: [http://localhost:3000](http://localhost:3000)
- PostgreSQL: `localhost:5432`

## Проверка (чек-лист для проверяющего)

### Проверка "зачет на 4"

1. Открыть UI: [http://localhost:8501](http://localhost:8501).
2. Загрузить `test_data/sample_test.csv` (или полный `test.csv`).
3. Нажать **Отправить** для запуска потока.
4. Нажать **Посмотреть результаты**:
  - отображаются 10 последних записей с `fraud_flag = 1` (если есть);
  - строится гистограмма по последним 100 скоров.
5. Проверить, что таблица `scores` наполняется:

```bash
docker compose exec -T postgres psql -U fraud_user -d fraud_db -c "select count(*) from scores;"
```

### Проверка "зачет на 5"

1. Открыть Grafana: [http://localhost:3000](http://localhost:3000), логин/пароль `admin/admin` (или пароль из вашего локального Grafana volume).
2. Открыть дашборд `HW2 Grade 5 Dashboard`.
3. Проверить:
  - работают фильтры `US State` и `Merch`;
  - есть график плотности распределения скоров;
  - есть график TPS;
  - есть barplot средней доли fraud по `cat_id` в последних 1000 транзакциях.

## Очистка

Остановить контейнеры:

```bash
docker compose down
```

Полная очистка (включая volumes):

```bash
docker compose down -v
```

