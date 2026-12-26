
import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.data.prepare_dataset import FEATURES


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_PATH = (
    PROJECT_ROOT / "data/splits/validation.csv"
)

MODEL_DIR = PROJECT_ROOT / "artifacts/models"
REPORT_DIR = PROJECT_ROOT / "reports"

TARGET_COLUMN = "target"

THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
]

MODELS = {
    "balanced": (
        MODEL_DIR / "baseline_logistic_regression.joblib"
    ),
    "unweighted": (
        MODEL_DIR / "logistic_regression_unweighted.joblib"
    ),
}


# ---------------------------------------------------------
# 2. LOAD VALIDATION DATA
# ---------------------------------------------------------

def load_validation_data():

    validation_df = pd.read_csv(VALIDATION_PATH)

    X_validation = validation_df[FEATURES]
    y_validation = validation_df[TARGET_COLUMN]

    print(f"Validation records: {len(validation_df)}")
    print(f"Features: {len(FEATURES)}")

    return X_validation, y_validation


# ---------------------------------------------------------
# 3. GENERATE PREDICTION PROBABILITIES
# ---------------------------------------------------------

def generate_probabilities(X_validation):

    model_probabilities = {}

    for model_name, model_path in MODELS.items():

        print(f"\nLoading model: {model_name}")

        model = joblib.load(model_path)

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        model_probabilities[model_name] = probabilities

        print(
            f"Generated probabilities: "
            f"{len(probabilities)}"
        )

    return model_probabilities


# ---------------------------------------------------------
# 4. EVALUATE A SINGLE THRESHOLD
# ---------------------------------------------------------

def evaluate_threshold(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


# ---------------------------------------------------------
# 5. ANALYSE ALL MODELS AND THRESHOLDS
# ---------------------------------------------------------

def run_threshold_analysis(
    y_validation,
    model_probabilities,
):

    results = []

    for model_name, probabilities in (
        model_probabilities.items()
    ):

        print(f"\nAnalysing model: {model_name}")

        for threshold in THRESHOLDS:

            metrics = evaluate_threshold(
                y_validation,
                probabilities,
                threshold,
            )

            metrics["model"] = model_name

            results.append(metrics)

    return pd.DataFrame(results)


# ---------------------------------------------------------
# 6. SAVE ANALYSIS REPORTS
# ---------------------------------------------------------

def save_reports(results, validation_records):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = REPORT_DIR / "threshold_analysis.csv"

    json_path = REPORT_DIR / "threshold_analysis.json"

    results.to_csv(
        csv_path,
        index=False,
    )

    report = {
        "evaluation_dataset": "validation",
        "validation_records": validation_records,
        "thresholds_evaluated": THRESHOLDS,
        "models_evaluated": list(MODELS.keys()),
        "results": results.to_dict(orient="records"),
    }

    with open(json_path, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print(f"\nCSV report saved: {csv_path}")
    print(f"JSON report saved: {json_path}")


# ---------------------------------------------------------
# 7. GENERATE THRESHOLD ANALYSIS PLOTS
# ---------------------------------------------------------

def plot_threshold_analysis(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Precision-Recall Curve
    plt.figure(figsize=(9, 6))

    for model_name in MODELS:

        model_results = results[
            results["model"] == model_name
        ].sort_values("recall")

        plt.plot(
            model_results["recall"],
            model_results["precision"],
            marker="o",
            label=model_name,
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    precision_recall_path = (
        REPORT_DIR / "threshold_precision_recall.png"
    )

    plt.savefig(
        precision_recall_path,
        dpi=150,
    )

    plt.close()

    # F1 Score vs Threshold
    plt.figure(figsize=(9, 6))

    for model_name in MODELS:

        model_results = results[
            results["model"] == model_name
        ].sort_values("threshold")

        plt.plot(
            model_results["threshold"],
            model_results["f1_score"],
            marker="o",
            label=model_name,
        )

    plt.xlabel("Classification Threshold")
    plt.ylabel("F1 Score")
    plt.title("F1 Score vs Classification Threshold")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    f1_path = (
        REPORT_DIR / "threshold_f1_comparison.png"
    )

    plt.savefig(
        f1_path,
        dpi=150,
    )

    plt.close()

    print(f"\nPrecision-Recall plot saved: {precision_recall_path}")
    print(f"F1 comparison plot saved: {f1_path}")


# ---------------------------------------------------------
# 8. MAIN EXECUTION
# ---------------------------------------------------------

def main():

    print("\nStarting threshold analysis...")

    X_validation, y_validation = load_validation_data()

    model_probabilities = generate_probabilities(
        X_validation
    )

    results = run_threshold_analysis(
        y_validation,
        model_probabilities,
    )

    save_reports(
    results,
    validation_records=len(y_validation),
    )
    plot_threshold_analysis(results)
    
    print("\n=== THRESHOLD ANALYSIS RESULTS ===")

    print(
        results[
            [
                "model",
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nThreshold analysis completed successfully.")


if __name__ == "__main__":
    main()

