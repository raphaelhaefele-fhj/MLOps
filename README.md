# ML Application with CI (Assignment 2)

Logistic regression on two features (`x1`, `x2`), trained on synthetic data,
served via a FastAPI REST API and built/tested/packaged with GitHub Actions.

## Local setup
```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
python data/generate_data.py
python -m app.train --train data/train_A.csv --model artifacts/model.joblib --metrics artifacts/train_metrics.json --version local
python -m app.predict --model artifacts/model.joblib --data data/test_A.csv --metrics artifacts/eval_metrics.json
pytest -v
```

## REST API
```bash
uvicorn app.api:app --reload
```
- `GET /health` – status and whether a model is loaded
- `POST /predict` – body `{"x1": 1.0, "x2": 0.5}` → `{"prediction": 1, "probability": 0.97}`
- Interactive docs: http://127.0.0.1:8000/docs

The model path defaults to `artifacts/model.joblib` and can be changed with the `MODEL_PATH` environment variable.

## CI pipeline
`.github/workflows/ci.yml` runs on every push to `main`: checkout → Python 3.12 →
install dependencies → generate data → train → evaluate → pytest → package → upload artifact.
