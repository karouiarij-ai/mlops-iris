mlflow:
mlflow ui --host 127.0.0.1 --port 5000

train:
python -m src.train

api:
uvicorn src.api.app:app --host 0.0.0.0 --port 8000

monitor:
python -m src.monitoring

test:
pytest -q

lint:
ruff check .

format:
ruff format .
