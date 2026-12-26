import os

import mlflow


def start_mlflow_logging(exp: str, run_name: str):
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise ValueError("Set the MLFLOW_TRACKING_URI env var")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp)
    return mlflow.start_run(run_name=run_name)
