import numpy as np, pandas as pd, os
from sklearn.datasets import make_classification
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

os.makedirs("reports", exist_ok=True)

# Reference data (training-like)
X_ref, y_ref = make_classification(n_samples=1500, n_features=20, n_informative=10, random_state=42)
ref = pd.DataFrame(X_ref, columns=[f"f{i}" for i in range(20)])
ref["target"] = y_ref

# Current data (simulate slight shift)
X_cur, y_cur = make_classification(n_samples=800, n_features=20, n_informative=9, shift=0.2, random_state=7)
cur = pd.DataFrame(X_cur, columns=[f"f{i}" for i in range(20)])
cur["target"] = y_cur

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=ref, current_data=cur)
report.save_html("reports/drift_report.html")
print("Drift report saved to reports/drift_report.html")
