from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime

default_args = {"owner": "airflow", "retries": 0}

with DAG(
    dag_id="mlops_train_register",
    start_date=datetime(2025, 9, 1),
    schedule_interval="@daily",
    catchup=False,
    default_args=default_args,
    tags=["mlops"],
) as dag:

    train = BashOperator(
        task_id="train_model",
        bash_command="export MLFLOW_TRACKING_URI=sqlite:///mlruns.db && python src/train.py"
    )

    register = BashOperator(
        task_id="register_best",
        bash_command="export MLFLOW_TRACKING_URI=sqlite:///mlruns.db && python src/register_best.py"
    )

    train >> register
