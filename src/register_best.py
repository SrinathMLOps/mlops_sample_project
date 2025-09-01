import os, mlflow, numpy as np
from mlflow.tracking import MlflowClient
from utils import get_tracking_uri
import yaml

CONFIG = yaml.safe_load(open('configs/config.yml'))
MODEL_NAME = CONFIG['model_name']

def main():
    mlflow.set_tracking_uri(get_tracking_uri())
    client = MlflowClient()

    exp = client.get_experiment_by_name(CONFIG['experiment_name'])
    if exp is None:
        raise SystemExit("Experiment not found. Run training first.")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.roc_auc DESC"],
        max_results=1
    )
    if not runs:
        raise SystemExit("No runs found.")

    best = runs[0]
    run_id = best.info.run_id
    source = f"{best.info.artifact_uri}/model"
    print("Best run:", run_id, "ROC-AUC:", best.data.metrics.get("roc_auc"))

    # Ensure registered model exists
    try:
        client.get_registered_model(MODEL_NAME)
    except Exception:
        client.create_registered_model(MODEL_NAME)

    # Create a new model version from best run
    mv = client.create_model_version(
        name=MODEL_NAME,
        source=source,
        run_id=run_id
    )
    print("Created model version:", mv.version)

    # Transition to Production (optional)
    if CONFIG.get("log_production_stage", True):
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=mv.version,
            stage="Production",
            archive_existing_versions=True
        )
        print(f"Promoted {MODEL_NAME} v{mv.version} to Production.")

if __name__ == "__main__":
    main()
