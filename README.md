# MLOps Sample Project (Local + Airflow-ready)

An end-to-end **MLOps** mini-project showing:
- Experiment tracking with **MLflow**
- Reproducible training with **scikit-learn**
- Simple REST inference with **FastAPI**
- Optional **Airflow** DAG to orchestrate training + registration
- Basic data **drift report** with Evidently

## 1) Quickstart (Local)

```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# Use a SQLite-backed MLflow tracking store (supports Model Registry)
export MLFLOW_TRACKING_URI=sqlite:///mlruns.db   # (Windows PowerShell: $env:MLFLOW_TRACKING_URI="sqlite:///mlruns.db")

# Train & log to MLflow
python src/train.py

# (Optional) Promote best model to 'Production' in the registry
python src/register_best.py

# Serve the latest Production model
uvicorn src.api:app --port 8000

# Test inference
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"features":[0.1, -1.2, 0.5, 1.0, -0.3, 0.7, -0.8, 0.2, -0.4, 1.1, -0.6, 0.9, -1.0, 0.3, 0.0, 0.4, -0.2, 0.8, -0.1, 0.6]}'

# Generate a drift report (opens reports/drift_report.html)
python src/drift_report.py
```

Open MLflow UI:
```bash
mlflow ui --port 5000
```

## 2) Airflow Orchestration (Optional)

> Airflow is heavy; install separately if needed.

```bash
# One-time setup
export AIRFLOW_HOME=$(pwd)/airflow
pip install 'apache-airflow==2.9.2' --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.9.2/constraints-3.11.txt

airflow db init
airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

# Start services (in two shells)
airflow webserver
airflow scheduler
```

Airflow will discover the DAG at `airflow/dags/train_register_dag.py` which:
1. Triggers `python src/train.py`
2. Then `python src/register_best.py`

## 3) Project Structure

```
mlops_sample_project/
├─ src/
│  ├─ train.py              # Train, log to MLflow
│  ├─ register_best.py      # Pick best run & register model
│  ├─ api.py                # FastAPI inference, loads Prod model
│  ├─ utils.py              # Common helpers
│  ├─ drift_report.py       # Evidently data drift HTML
├─ airflow/
│  └─ dags/
│     └─ train_register_dag.py
├─ configs/
│  └─ config.yml            # Hyperparams & settings
├─ data/                    # (optional CSVs; we generate synthetic if absent)
├─ reports/
│  └─ drift_report.html     # (generated)
├─ requirements.txt
├─ README.md
```

## 4) Notes
- Uses **synthetic classification data** if no CSV provided (so it runs anywhere).
- Model registry requires a DB-backed tracking store (we use SQLite via `MLFLOW_TRACKING_URI=sqlite:///mlruns.db`).
- For production, consider Dockerizing the API and using a managed DB for MLflow.
