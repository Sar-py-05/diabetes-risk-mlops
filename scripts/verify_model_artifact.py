"""
Verify that the saved model can be loaded and used for inference
without retraining.
"""

import joblib
import pandas as pd

from src.data.prepare_dataset import FEATURES


MODEL_PATH = "artifacts/models/baseline_logistic_regression.joblib"
VALIDATION_PATH = "data/splits/validation.csv"


def main():

    print("Loading saved model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    validation_df = pd.read_csv(
        VALIDATION_PATH,
        nrows=10,
    )

    X = validation_df[FEATURES]

    print("\nRunning inference on 10 records...")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    assert len(predictions) == 10
    assert probabilities.shape == (10, 2)
    assert set(predictions).issubset({0, 1})

    print("\n=== INFERENCE RESULTS ===")

    for index in range(len(predictions)):

        print(
            f"Record {index + 1}: "
            f"Prediction={predictions[index]}, "
            f"Probability={probabilities[index][1]:.4f}"
        )

    print("\nModel artifact verification successful.")


if __name__ == "__main__":
    main()
