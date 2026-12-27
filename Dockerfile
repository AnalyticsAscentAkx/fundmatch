FROM python:3.13-slim

WORKDIR /app

# Show log lines at once instead of holding them back.
ENV PYTHONUNBUFFERED=1

# Libraries first: Docker reuses this slow step as long as the lists do not change.
COPY requirements-api.txt ./
COPY functions/agent/requirements.txt functions/agent/
RUN pip install --no-cache-dir -r requirements-api.txt

COPY fundmatch/ fundmatch/

# Run as a normal user, not as the administrator (root).
RUN useradd --create-home appuser
USER appuser

ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION
ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn fundmatch.api:app --host 0.0.0.0 --port $PORT"]
