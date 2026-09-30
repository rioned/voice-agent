# Umvikana in one image: the venv the relay needs, plus livekit-server.
#
#   docker compose build
#
# The livekit-server binary is taken from the official image (pinned 1.13.5,
# the version the relay is developed against), so the build only needs Docker
# Hub. Secrets are NOT baked in: .dockerignore keeps .env, certs/ and var/
# out of the image, and compose mounts them at runtime.
FROM livekit/livekit-server:v1.13.5 AS livekit

FROM python:3.13-slim

# run.sh and scripts/make-certs.sh use curl, openssl, ip and hostname;
# libgomp1 is required by ctranslate2 (faster-whisper).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl openssl iproute2 hostname libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# run.sh expects the interpreter at .venv/bin/python.
COPY requirements.txt .
RUN python -m venv /app/.venv \
    && /app/.venv/bin/pip install --no-cache-dir -r requirements.txt

COPY --from=livekit /livekit-server /usr/local/bin/livekit-server

COPY . .
ENV PATH="/app/.venv/bin:${PATH}"
RUN chmod +x run.sh scripts/make-certs.sh

# 8600 the page (HTTPS in lan mode) · 7890 LiveKit signaling
# 7891/7892 LiveKit WebRTC audio, TCP and UDP
EXPOSE 8600 7890 7891 7892/udp

# run.sh launches livekit-server, the agent worker and the web server
# together, and stops the rest if any one of them dies.
CMD ["./run.sh"]
