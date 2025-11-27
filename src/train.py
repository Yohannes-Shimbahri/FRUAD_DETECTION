import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from mlflow.models import infer_signature
import os
import mlflow

from sklearn.model_selection import train_test_split, GridSearchCV
from urllib.parse import urlparse


os.environ["MLFLOW_TRACKING_URL"] = (
    "https://dagshub.com/Yohannes-Shimbahri/machine-learning-pipeline.mlflow"
)
os.environ["MLFLOW_TRACKING_USERNAME"] = "Yohannes-Shimbahri"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "f24cfa7c3608f36568e8acc210c22b01059e2615"


def hyperparameter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(
        estimator=rf, param_grid=param_grid, cv=3, n_jobs=2, verbose=2
    )
    grid_search.fit(X_train, y_train)
    return grid_search


## load the parameters from params.yaml

with open("params.yaml", "r") as f:
    params_yaml = yaml.safe_load(f)

train_params = params_yaml["train"]
eval_params = params_yaml.get("feature_engineering", {})
# Metric thresholds
THRESHOLDS = train_params["thresholds"]


def should_retrain(model_path, X_eval, y_eval):
    """Check if retraining is needed based on thresholds"""
    if not os.path.exists(model_path):
        print("No existing model found → Training required")
        return True

    # Load existing model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load scaler
    scaler_path = model_path.replace("model.pkl", "scaler.pkl")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    X_eval_scaled = scaler.transform(X_eval)
    y_pred = model.predict(X_eval_scaled)
    y_pred_proba = model.predict_proba(X_eval_scaled)[:, 1]

    f1 = f1_score(y_eval, y_pred)
    roc_auc = roc_auc_score(y_eval, y_pred_proba)

    print(f"Existing model metrics → F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

    if f1 < THRESHOLDS["f1_score"] or roc_auc < THRESHOLDS["roc_auc"]:
        print("Metrics below threshold → Retraining required")
        return True
    else:
        print("Metrics above threshold → Skipping training")
        return False


def train(
    data_path, model_path, random_state, n_estimators, max_depth, eval_data_path=None
):
    df_train = pd.read_parquet(data_path)
    X = df_train.drop(columns=["isFraud"])
    y = df_train["isFraud"]

    # Load evaluation dataset if provided
    if eval_data_path:
        df_eval = pd.read_parquet(eval_data_path)
        X_eval = df_eval.drop(columns=["isFraud"])
        y_eval = df_eval["isFraud"]
    else:
        # fallback: split training data
        X, X_eval, y, y_eval = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )

    mlflow.set_tracking_uri(
        "https://dagshub.com/Yohannes-Shimbahri/machine-learning-pipeline.mlflow"
    )

    ## Check if retraining is needed
    if not should_retrain(model_path, X_eval, y_eval):
        return  # skip training

    ## start the mlflow run
    with mlflow.start_run():
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )
        print(
            f"Before SMOTE - Train size: {len(X_train)}, Fraud rate: {y_train.mean():.4%}"
        )

        smote = SMOTE(
            sampling_strategy=0.3, random_state=random_state
        )  # 30% fraud in training
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

        print(
            f"After SMOTE - Train size: {len(X_train_resampled)}, Fraud rate: {y_train_resampled.mean():.4%}"
        )

        # Sample to reduce memory usage
        sample_size = 500_000  # adjust based on your RAM
        if len(X_train_resampled) > sample_size:
            X_train_resampled = X_train_resampled.sample(
                n=sample_size, random_state=random_state
            )
            y_train_resampled = y_train_resampled.loc[X_train_resampled.index]

        # Log SMOTE info
        mlflow.log_param("smote_applied", True)
        mlflow.log_param("smote_sampling_strategy", 0.3)
        mlflow.log_metric("train_fraud_rate_before_smote", y_train.mean())
        mlflow.log_metric("train_fraud_rate_after_smote", y_train_resampled.mean())

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_resampled)
        X_eval_scaled = scaler.transform(X_eval)  # Use evaluation data for final check

        signature = infer_signature(X_train_resampled, y_train_resampled)

        ## df_trainine hyperparameter grid

        param_grid = {
            "n_estimators": [100],
            "max_depth": [5, 10],
            "min_samples_split": [2],
            "min_samples_leaf": [1],
        }

        grid_search = hyperparameter_tuning(
            X_train_scaled, y_train_resampled, param_grid
        )

        ## get the best model
        best_model = grid_search.best_estimator_

        # predict and evaluate model

        y_val_pred = best_model.predict(X_eval_scaled)
        y_val_pred_proba = best_model.predict_proba(X_eval_scaled)[:, 1]

        accuracy = accuracy_score(y_eval, y_val_pred)
        precision = precision_score(y_eval, y_val_pred)
        recall = recall_score(y_eval, y_val_pred)
        f1 = f1_score(y_eval, y_val_pred)
        roc_auc = roc_auc_score(y_eval, y_val_pred_proba)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")

        ## Log additional metrics \
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_param("best_n_estimators", grid_search.best_params_["n_estimators"])
        mlflow.log_param("best_max_depth", grid_search.best_params_["max_depth"])
        mlflow.log_param(
            "best_samples_split", grid_search.best_params_["min_samples_split"]
        )
        mlflow.log_param(
            "best_samples_leaf", grid_search.best_params_["min_samples_leaf"]
        )

        ## log confussion matric and classification report

        cm = confusion_matrix(y_eval, y_val_pred)
        cr = classification_report(y_eval, y_val_pred)

        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        print("\n" + "=" * 80)
        print("SAVING MODEL LOCALLY...")
        print("=" * 80)

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

        print(f"✅ Model saved successfully to: {model_path}")
        print(f"📦 File size: {os.path.getsize(model_path) / (1024 * 1024):.2f} MB")

        # Also save the scaler
        scaler_path = model_path.replace("model.pkl", "scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"✅ Scaler saved to: {scaler_path}")

        print("\n" + "=" * 80)
        print("LOGGING TO MLFLOW/DAGSHUB...")
        print("=" * 80)

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != "file":
            try:
                # Use artifact logging instead of sklearn.log_model
                mlflow.log_artifact(model_path)
                mlflow.log_artifact(scaler_path)

                # Optionally log model metadata
                model_info = {
                    "model_type": "RandomForestClassifier",
                    "best_params": grid_search.best_params_,
                    "metrics": {
                        "precision": float(precision),
                        "recall": float(recall),
                        "f1_score": float(f1),
                        "roc_auc": float(roc_auc),
                    },
                }
                mlflow.log_dict(model_info, "model_info.json")

                print("✅ Model logged to DagHub successfully!")

            except Exception as e:
                print(f"⚠️  Could not log model to DagHub: {e}")
                print(
                    "⚠️  This is a known DagHub limitation - your model is safe locally!"
                )
        else:
            # For local file tracking
            mlflow.sklearn.log_model(best_model, "model", signature=signature)

        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(
            f"📊 Metrics: Precision={precision:.2%}, Recall={recall:.2%}, ROC-AUC={roc_auc:.4f}"
        )
        print(f"💾 Model: {os.path.abspath(model_path)}")


if __name__ == "__main__":
    train(
        train_params["data"],
        train_params["model"],
        train_params["random_state"],
        train_params["n_estimators"],
        train_params["max_depth"],
        eval_data_path=eval_params.get("eval_data"),
    )
