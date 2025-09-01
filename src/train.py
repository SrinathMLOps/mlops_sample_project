import os, yaml, mlflow, mlflow.sklearn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from joblib import dump
from utils import ensure_experiment, get_tracking_uri

CONFIG = yaml.safe_load(open('configs/config.yml'))

def load_or_generate_data():
    # Generate synthetic binary classification; replace with real CSV if available
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=10,
                               n_redundant=2, random_state=CONFIG['random_state'])
    return X, y

def build_pipeline():
    model = LogisticRegression(**CONFIG['model']['params'])
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    return pipe

def main():
    mlflow.set_tracking_uri(get_tracking_uri())
    exp_id = ensure_experiment(CONFIG['experiment_name'])
    mlflow.set_experiment(CONFIG['experiment_name'])
    mlflow.sklearn.autolog(log_models=True)

    X, y = load_or_generate_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG['test_size'], random_state=CONFIG['random_state']
    )

    with mlflow.start_run(run_name='train-logreg') as run:
        pipe = build_pipeline()
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:,1]

        metrics = {
            'roc_auc': roc_auc_score(y_test, y_proba),
            'f1': f1_score(y_test, y_pred),
            'accuracy': accuracy_score(y_test, y_pred),
        }
        for k,v in metrics.items():
            mlflow.log_metric(k, float(v))

        # also save a portable copy
        os.makedirs('artifacts', exist_ok=True)
        dump(pipe, 'artifacts/model.joblib')
        mlflow.log_artifact('artifacts/model.joblib')

        print('Metrics:', metrics)
        print('Run ID:', run.info.run_id)

if __name__ == "__main__":
    main()
