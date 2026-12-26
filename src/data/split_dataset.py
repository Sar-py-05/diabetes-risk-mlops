
"""
Create reproducible stratified train/validation/test splits.

The prepared dataset contains:
- Approved model features
- Binary target
- BRFSS survey metadata

Survey metadata is retained in split files but excluded
from the model feature matrix.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.prepare_dataset import (
    FEATURES,
    SURVEY_COLUMNS,
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes_modeling_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

TARGET_COLUMN = "target"

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

EXPECTED_COLUMNS = FEATURES + [
    TARGET_COLUMN,
] + SURVEY_COLUMNS


# --------------------------------------------------
# 2. INPUT VALIDATION
# --------------------------------------------------

def validate_dataset(df):

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df[EXPECTED_COLUMNS].isna().all().any():
        raise ValueError(
            "One or more required columns contain only missing values."
        )

    actual_targets = set(df[TARGET_COLUMN].unique())

    if actual_targets != {0, 1}:
        raise ValueError(
            f"Unexpected target values: {actual_targets}"
        )

    if not abs(
        TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE - 1.0
    ) < 1e-9:
        raise ValueError("Split proportions must total 1.0.")

# --------------------------------------------------
# 3. TARGET DISTRIBUTION REPORTING
# --------------------------------------------------

def get_target_distribution(df):

    counts = df[TARGET_COLUMN].value_counts().sort_index()

    total = len(df)

    return {
        str(label): {
            "count": int(count),
            "percentage": round(
                count / total * 100, 4
            ),
        }
        for label, count in counts.items()
    }


# --------------------------------------------------
# 4. STRATIFIED DATA SPLITTING
# --------------------------------------------------

def create_splits(df):

    train_df, remaining_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    validation_df, test_df = train_test_split(
        remaining_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=remaining_df[TARGET_COLUMN],
    )

    return train_df, validation_df, test_df


# --------------------------------------------------
# 5. SPLIT REPORT
# --------------------------------------------------

def build_report(
    original_df,
    train_df,
    validation_df,
    test_df,
):

    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

    report = {
        "input_records": len(original_df),
        "random_state": RANDOM_STATE,
        "split_proportions": {
            "train": TRAIN_SIZE,
            "validation": VALIDATION_SIZE,
            "test": TEST_SIZE,
        },
        "target_column": TARGET_COLUMN,
        "model_features": FEATURES,
        "excluded_from_model_features": [
            TARGET_COLUMN,
            *SURVEY_COLUMNS,
        ],
        "splits": {},
    }

    for name, split_df in splits.items():

        report["splits"][name] = {
            "records": len(split_df),
            "target_distribution": (
                get_target_distribution(split_df)
            ),
        }

    return report


# --------------------------------------------------
# 6. PIPELINE EXECUTION
# --------------------------------------------------

def run_split():

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Prepared dataset not found: {INPUT_PATH}"
        )

    print("Loading prepared dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Loaded records: {len(df):,}")

    validate_dataset(df)

    print("Input validation successful.")

    train_df, validation_df, test_df = create_splits(df)

    # Restore consistent column ordering.
    train_df = train_df[EXPECTED_COLUMNS]
    validation_df = validation_df[EXPECTED_COLUMNS]
    test_df = test_df[EXPECTED_COLUMNS]

    total_split_records = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    if total_split_records != len(df):
        raise RuntimeError(
            "Split record count does not match input."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
    )

    report = build_report(
        df,
        train_df,
        validation_df,
        test_df,
    )

    report_path = OUTPUT_DIR / "split_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n=== SPLIT RESULTS ===")

    for name, split_info in report["splits"].items():

        print(
            f"{name}: "
            f"{split_info['records']:,} records"
        )

        print(
            "Target distribution: "
            f"{split_info['target_distribution']}"
        )

    print("\nSplit process completed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_split()

