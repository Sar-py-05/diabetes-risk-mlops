
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline

from src.data.prepare_dataset import FEATURES
from src.features.preprocess import build_preprocessor


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data/splits/train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data/splits/validation.csv"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts/models"
REPORT_DIR = PROJECT_ROOT / "reports"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"

TARGET_COLUMN = "target"
RANDOM_STATE = 42

EXPERIMENT_CONFIG = {
    "name": "logistic_regression_unweighted",
    "run_name": "logistic-regression-unweighted",
    "mlflow_experiment": "diabetes-risk-baseline",
    "class_weight": None,
    "threshold": 0.5,
}

MODEL_PATH = (
    ARTIFACT_DIR / f"{EXPERIMENT_CONFIG['name']}.joblib"
)

METRICS_FILENAME = (
    "baseline_model_metrics.json"
    if EXPERIMENT_CONFIG["name"] == "baseline_logistic_regression"
    else f"{EXPERIMENT_CONFIG['name']}_metrics.json"
)

METRICS_PATH = REPORT_DIR / METRICS_FILENAME


# ---------------------------------------------------------
# 2. BUILD MODEL PIPELINE
# ---------------------------------------------------------

def build_model_pipeline():

    preprocessor = build_preprocessor()

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight=EXPERIMENT_CONFIG["class_weight"],
        random_state=RANDOM_STATE,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return model


# ---------------------------------------------------------
# 3. EVALUATE MODEL
# ---------------------------------------------------------

def evaluate_model(model, X_validation, y_validation):

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (
        probabilities >= EXPERIMENT_CONFIG["threshold"]
    ).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_validation, predictions)
        ),
        "precision": float(
            precision_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(
                y_validation,
                probabilities,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_validation,
            predictions,
        ).tolist(),
        "classification_report": classification_report(
            y_validation,
            predictions,
            zero_division=0,
            output_dict=True,
        ),
    }

    return metrics


# ---------------------------------------------------------
# 4. SAVE MODEL ARTIFACT
# ---------------------------------------------------------

def save_model(model):

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, MODEL_PATH)

    print(f"Model saved: {MODEL_PATH}")


# ---------------------------------------------------------
# 5. MODEL CONFIGURATION
# ---------------------------------------------------------

def model_configuration():

    return {
        "algorithm": "LogisticRegression",
        "max_iter": 1000,
        "class_weight": EXPERIMENT_CONFIG["class_weight"],
        "random_state": RANDOM_STATE,
    }


# ---------------------------------------------------------
# 6. SAVE METRICS REPORT
# ---------------------------------------------------------

def save_metrics(metrics, train_records, validation_records):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "experiment": EXPERIMENT_CONFIG["name"],
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": {
            "training_records": train_records,
            "validation_records": validation_records,
            "target_column": TARGET_COLUMN,
            "feature_count": len(FEATURES),
            "features": FEATURES,
            "excluded_from_model": [
                "_LLCPWT",
                "_STSTR",
                "_PSU",
            ],
        },

        "model": model_configuration(),

        "preprocessing": {
            "numerical_imputation": "median",
            "numerical_scaling": "standard",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "one_hot",
            "unknown_categories": "ignore",
        },

        "evaluation": {
            "dataset": "validation",
            "classification_threshold": (
                EXPERIMENT_CONFIG["threshold"]
            ),
            "metrics": metrics,
        },

        "environment": {
            "scikit_learn_version": sklearn.__version__,
            "random_state": RANDOM_STATE,
        },

        "model_artifact": str(
            MODEL_PATH.relative_to(PROJECT_ROOT)
        ),
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print(f"Metrics report saved: {METRICS_PATH}")


# ---------------------------------------------------------
# 7. LOG EXPERIMENT TO MLFLOW
# ---------------------------------------------------------

def log_mlflow_run(
    model,
    metrics,
    train_records,
    validation_records,
):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(
        EXPERIMENT_CONFIG["mlflow_experiment"]
    )

    with mlflow.start_run(
        run_name=EXPERIMENT_CONFIG["run_name"]
    ) as run:

        params = {
            **model_configuration(),

            "experiment_name": EXPERIMENT_CONFIG["name"],
            "training_records": train_records,
            "validation_records": validation_records,
            "feature_count": len(FEATURES),

            "numerical_imputation": "median",
            "numerical_scaling": "standard",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "one_hot",
            "unknown_categories": "ignore",

            "classification_threshold": (
                EXPERIMENT_CONFIG["threshold"]
            ),
        }

        mlflow.log_params(params)

        scalar_metrics = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }

        mlflow.log_metrics(scalar_metrics)

        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(METRICS_PATH))

        mlflow.sklearn.log_model(
            sk_model=model,
            name=f"{EXPERIMENT_CONFIG['name']}-model",
            skops_trusted_types=["numpy.dtype"],
        )

        print("\nMLflow logging completed.")
        print(f"Experiment: {EXPERIMENT_CONFIG['mlflow_experiment']}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Tracking database: {MLFLOW_DB_PATH}")

        return run.info.run_id


# ---------------------------------------------------------
# 8. MAIN TRAINING WORKFLOW
# ---------------------------------------------------------

def run_training():

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET_COLUMN]

    X_validation = validation_df[FEATURES]
    y_validation = validation_df[TARGET_COLUMN]

    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(validation_df)}")
    print(f"Features: {len(FEATURES)}")

    print("\nBuilding model pipeline...")

    model = build_model_pipeline()

    print("\nTraining model...")

    model.fit(
        X_train,
        y_train,
    )

    print("\nEvaluating model...")

    metrics = evaluate_model(
        model,
        X_validation,
        y_validation,
    )

    print("\nValidation metrics:")

    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")

    print("\nSaving model and metrics...")

    save_model(model)

    save_metrics(
        metrics,
        train_records=len(train_df),
        validation_records=len(validation_df),
    )

    print("\nLogging experiment to MLflow...")

    log_mlflow_run(
        model,
        metrics,
        train_records=len(train_df),
        validation_records=len(validation_df),
    )

    print(
        f"\nExperiment '{EXPERIMENT_CONFIG['name']}' "
        "completed successfully."
    )


# ---------------------------------------------------------
# 9. EXECUTION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    run_training()
