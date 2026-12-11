FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY config ./config
COPY rag ./rag

RUN useradd --uid 10001 --create-home app && mkdir -p /app/data /app/models && chown -R app /app
USER app

# data/ (documents + indexes) and models/ (Hugging Face cache) are mounted as volumes
EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
