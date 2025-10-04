# Npontu Technologies Assignment - ML Pipeline and REST API

This respository contains a simple machine learning pipeline using the Iris dataset: data preprocessing, training a PyTorch model (100% test accuracy), evaluation, and deplopyment as a FastAPI REST API.

## Setup
1. Activate virtual env: `venv\Scripts\activate` (Windows).
2. Install dependacies: `pip install -r requirements.txt`.
3. Run training: `python pipeline.py` (generates `iris_model.pth`).
4. Run API: `python run.py`.
5. Test API: `curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"features\": [5.1, 3.5, 1.4, 0.2]}"` (expected: `{"prediction":"Iris-setosa"}`).

## Files
- `pipeline.py`: Loads data, preprocesses, trains, evaluates (100% accuracy), and saves model.
- `app.py`: FastAPI REST API for productions.
- `run.py`: Lanches the server (Windows workaround).
- `iris_model.pth`: Trained model weights.
- `requirements.txt`: Dependencies.
- `Iris.csv`: Dataset (optional).

## Monitoring Model Performance in Production
To monitor degradation:
- Track metrics (accuracy, precision, recall, F1-score) using Prometheus or ELK stack with alerts for drops (e.g., 5% decline).
- Detect data drift with statistical tests (e.g., KolmogorovSmirnov) or Alibi Detect on input distributions; retrain if detected.
- Monitor model drift by comparing predictions against a baseline via shadow testing.
- Log inputs, outputs, latencies, and errors with FastAPI middleware; visualize trends in Grafana or Datadog.
- Use A/B testing and canary releases for new models on subset traffic.