FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

EXPOSE 8000

# IMPORTANT: point the container to MLflow running on your host
# On Windows/Mac Docker Desktop provides host.docker.internal
ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
