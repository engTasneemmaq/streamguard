FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim AS runtime

RUN groupadd -r streamguard && useradd -r -g streamguard -u 10001 streamguard
WORKDIR /app

COPY --from=builder /install /usr/local
COPY streamguard ./streamguard
COPY docs ./docs

USER streamguard
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["uvicorn", "streamguard.app:app", "--host", "0.0.0.0", "--port", "8000"]
