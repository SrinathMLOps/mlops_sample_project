from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np, joblib, os, mlflow
from utils import latest_production_model_uri, get_tracking_uri

app = FastAPI(title="MLOps Sample Inference API")

class PredictRequest(BaseModel):
    features: list[float] = Field(..., description="Numeric feature vector length 20")

def load_model():
    # Try MLflow Production model first
    mlflow.set_tracking_uri(get_tracking_uri())
    uri = latest_production_model_uri("synthetic-clf")
    if uri:
        try:
            model = mlflow.pyfunc.load_model(uri)
            return model
        except Exception:
            pass
    # Fallback to local artifact
    return joblib.load("artifacts/model.joblib")

MODEL = load_model()

@app.post("/predict")
def predict(req: PredictRequest):
    x = np.array(req.features, dtype=float).reshape(1, -1)
    try:
        # mlflow.pyfunc model or sklearn pipeline both support predict_proba
        if hasattr(MODEL, "predict_proba"):
            proba = MODEL.predict_proba(x)[:,1].tolist()[0]
        else:
            proba = float(MODEL.predict(x)[0])
        return {"probability": proba}
    except Exception as e:
        return {"error": str(e)}
