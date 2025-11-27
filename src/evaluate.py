import pandas as pd
import pickle
import yaml
from sklearn.metrics import accuracy_score
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
import os
import mlflow
from urllib.parse import urlparse


os.environ["MLFLOW_TRACKING_URL"] = (
    "https://dagshub.com/Yohannes-Shimbahri/machine-learning-pipeline.mlflow"
)
os.environ["MLFLOW_TRACKING_USERNAME"] = "Yohannes-Shimbahri"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "f24cfa7c3608f36568e8acc210c22b01059e2615"


## load the parameters from params.yaml

with open("params.yaml", "r") as f:
    params_yaml = yaml.safe_load(f)

train_params = params_yaml["train"]


def evaluate(data_path, model_path):
    df = pd.read_parquet(data_path)
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    mlflow.set_tracking_uri(
        "https://dagshub.com/Yohannes-Shimbahri/machine-learning-pipeline.mlflow"
    )

    ## load the model from disk
    model = pickle.load(open(model_path, "rb"))
    scaler_path = model_path.replace("model.pkl", "scaler.pkl")
    scaler = pickle.load(open(scaler_path, "rb"))

    ## Scale the features (CRITICAL - must match training!)
    X_scaled = scaler.transform(X)

    ## Convert DataFrame to NumPy array
    if hasattr(X_scaled, "values"):
        X_scaled = X_scaled.values

    ## Start MLflow run for evaluation
    with mlflow.start_run():
        # Make predictions
        predictions = model.predict(X_scaled)
        predictions_proba = model.predict_proba(X_scaled)[:, 1]

        # Calculate metrics
        accuracy = accuracy_score(y, predictions)
        precision = precision_score(y, predictions)
        recall = recall_score(y, predictions)
        f1 = f1_score(y, predictions)
        roc_auc = roc_auc_score(y, predictions_proba)
        cm = confusion_matrix(y, predictions)
        cr = classification_report(y, predictions)

        # Log metrics to MLflow
        mlflow.log_metric("eval_accuracy", accuracy)
        mlflow.log_metric("eval_precision", precision)
        mlflow.log_metric("eval_recall", recall)
        mlflow.log_metric("eval_f1_score", f1)
        mlflow.log_metric("eval_roc_auc", roc_auc)
        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        # Print results
        print(f"Model Accuracy: {accuracy:.4f}")
        print(f"Model Precision: {precision:.4f}")
        print(f"Model Recall: {recall:.4f}")
        print(f"Model F1-Score: {f1:.4f}")
        print(f"Model ROC-AUC: {roc_auc:.4f}")
        print("\nConfusion Matrix:\n", cm)
        print("\nClassification Report:\n", cr)


if __name__ == "__main__":
    eval_params = params_yaml["feature_engineering"]
    evaluate(eval_params["eval_output"], train_params["model"])
