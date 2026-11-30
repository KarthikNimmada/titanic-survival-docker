# Titanic Dataset Analytics & Survival Prediction (Python + Docker)

A containerized Python FastAPI and scikit-learn service built directly from the provided 891-passenger Titanic dataset and age-group summary table.

## Project Structure

- `data/raw_dataset.csv` — Original multi-section dataset (age-group summary + 891 passenger rows)
- `prepare_data.py` — Parses, validates all counts against the summary table, and exports clean CSVs
- `train.py` — Builds a scikit-learn preprocessing + `RandomForestClassifier` pipeline, evaluates with 5-fold CV, and saves `model/titanic_model.joblib` and `model/metrics.json`
- `schema.py` — Pydantic request/response schemas
- `app.py` — FastAPI service exposing analytics, passenger lookup, and survival prediction endpoints
- `tests/test_app.py` — Integrity and API endpoint tests
- `Dockerfile` & `compose.yaml` — Container build and run definitions

## Build and Run with Docker

```bash
docker build -t titanic-survival-api:latest .
docker run -d --name titanic-survival-api -p 8001:8000 titanic-survival-api:latest
```

Or using Docker Compose:

```bash
docker compose up -d --build
```

Once running, open interactive API docs at `http://localhost:8001/docs`.

## Endpoints

- `GET /` — Service overview
- `GET /health` — Health check
- `GET /metrics` — 5-fold CV accuracy, ROC-AUC, and F1 metrics
- `GET /analytics` — Survival breakdown by sex, passenger class, and age group
- `GET /analytics/age-groups` — Age-group table matching the dataset summary
- `GET /passengers` — Filterable passenger records (`age_group`, `sex`, `pclass`, `survived`, `limit`, `offset`)
- `GET /passengers/{passenger_id}` — Single passenger lookup
- `POST /predict` — Predict survival for one passenger
- `POST /predict/batch` — Predict survival for multiple passengers

### Example Prediction Request

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":1,"sex":"female","age":29,"sibsp":0,"parch":0,"fare":85.0,"embarked":"C"}'
```
