FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    LOG_LEVEL=INFO \
    RATE_LIMIT_PER_MIN=60

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py sms_preprocessing.py model_metrics.json ./
COPY models ./models
COPY static ./static
COPY templates ./templates

# Run as non-root user (compatible with Hugging Face Spaces UID 1000)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 60"]
