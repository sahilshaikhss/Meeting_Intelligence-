FROM node:22-bookworm-slim AS web
WORKDIR /app
COPY package*.json ./
COPY frontend/package.json frontend/
COPY backend/api/package.json backend/api/
RUN npm ci
COPY frontend frontend
RUN npm run build && npm prune --omit=dev

FROM python:3.11-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 libportaudio2 tini && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio && pip install --no-cache-dir -r backend/requirements.txt
COPY --from=web /usr/local/bin/node /usr/local/bin/node
COPY --from=web /app/node_modules node_modules
COPY --from=web /app/frontend/dist frontend/dist
COPY backend backend
COPY data /opt/meeting-seed
ENV NODE_ENV=production API_PORT=8080 PYTHONPATH=/app/backend:/app MEETING_DATA_DIR=/home/meeting/data MEETING_EPHEMERAL_AUDIO=1 HF_HOME=/home/meeting/model-cache
EXPOSE 8080
ENTRYPOINT ["/usr/bin/tini","-g","--"]
CMD ["bash","backend/scripts/azure-start.sh"]
