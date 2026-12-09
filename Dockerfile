FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MOONEY_DB_PATH=/data/mooney_mix.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "mooney_mix_align.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
