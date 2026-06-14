FROM python:3.11-slim

WORKDIR /app

# LightGBM/CatBoost нуждаются в libgomp (OpenMP) в slim-образе
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Создание директории для логов
RUN mkdir -p /app/logs && \
    touch /app/logs/service.log && \
    chmod -R 777 /app/logs  # Права на запись для всех пользователей

# Установка зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование исходного кода
COPY . .

# Экспозиция порта для Prometheus
EXPOSE 8000

CMD ["python", "./app/app.py"]