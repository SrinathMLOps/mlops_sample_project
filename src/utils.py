import os, json, joblib, mlflow, numpy as np, pandas as pd
from typing import Optional

def get_tracking_uri():
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")

def ensure_experiment(name: str) -> int:
    mlflow.set_tracking_uri(get_tracking_uri())
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name)
    else:
        exp_id = exp.experiment_id
    return exp_id

def save_local_model(sk_model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(sk_model, path)
    return path

def latest_production_model_uri(model_name: str) -> Optional[str]:
    client = mlflow.MlflowClient(tracking_uri=get_tracking_uri())
    try:
        recs = client.get_latest_versions(model_name, stages=["Production"])
        if recs:
            return recs[0].source  # run artifact URI
    except Exception:
        pass
    return None
