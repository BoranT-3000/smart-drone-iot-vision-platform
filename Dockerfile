# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    tini \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh


FROM base AS web_app
COPY docker/requirements.web_app.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt
COPY --chown=appuser:appgroup web_app /app/web_app
RUN mkdir -p /data/web_app /app/web_app/uploads /app/web_app/faiss_db /app/web_app/state /app/web_app/flask_session \
    && chown -R appuser:appgroup /data /app/web_app
ENV APP_MODE=web_app \
    MQTT_BROKER=mqtt \
    SMART_DASHBOARD_DB_PATH=/data/web_app/smart_dashboard.db
USER appuser
EXPOSE 5000
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["web_app"]


FROM base AS simple_terminal
COPY docker/requirements.simple_terminal.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt
COPY --chown=appuser:appgroup simple_terminal /app/simple_terminal
RUN mkdir -p /app/simple_terminal/config /app/simple_terminal/data /app/simple_terminal/logs /app/simple_terminal/database /app/simple_terminal/exports /app/simple_terminal/models/custom \
    && chown -R appuser:appgroup /app/simple_terminal
ENV APP_MODE=simple_terminal \
    MQTT_BROKER=mqtt
USER appuser
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["simple_terminal"]


FROM base AS termus_maxiumus
COPY docker/requirements.termus_maxiumus.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt
COPY --chown=appuser:appgroup termus_maxiumus /app/termus_maxiumus
RUN mkdir -p /app/termus_maxiumus/config /app/termus_maxiumus/data /app/termus_maxiumus/logs /app/termus_maxiumus/database /app/termus_maxiumus/charts /app/termus_maxiumus/models/custom \
    && chown -R appuser:appgroup /app/termus_maxiumus
ENV APP_MODE=termus_maxiumus \
    MQTT_BROKER=mqtt
USER appuser
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["termus_maxiumus"]
