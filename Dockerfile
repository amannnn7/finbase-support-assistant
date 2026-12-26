FROM python:3.11-slim
WORKDIR /app
ENV FASTEMBED_CACHE_PATH=/app/models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m app.rag
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
