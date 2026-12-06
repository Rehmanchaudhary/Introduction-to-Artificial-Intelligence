# Dockerfile -- Titanic FastAPI service (Lab 6)
# Build & run (Docker Desktop must be running):
#   docker build -t titanic-fastapi:latest .
#   docker run -p 8000:8000 titanic-fastapi:latest
#   curl http://localhost:8000/health
# NOTE: provided for local use; not built in the lab VM (no Docker daemon).

FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py schemas.py ./
COPY *.pkl ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
