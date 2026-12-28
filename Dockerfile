FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --system --no-cache -r requirements.txt

COPY . .
RUN mkdir -p /data/chroma_db /data/logs /data/hf_cache

EXPOSE 8000 8001 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

