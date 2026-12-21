FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080 HOST=0.0.0.0
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY weights/ ./weights/
COPY scripts/ ./scripts/
RUN python scripts/download_weights.py
EXPOSE 8080
CMD ["python", "backend/server.py"]
