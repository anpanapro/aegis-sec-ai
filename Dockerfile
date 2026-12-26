FROM python:3.12-slim

RUN useradd --create-home --uid 10001 --shell /sbin/nologin aegis

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=aegis:aegis server/ ./server/
COPY --chown=aegis:aegis config/ ./config/

USER aegis
EXPOSE 8080
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
