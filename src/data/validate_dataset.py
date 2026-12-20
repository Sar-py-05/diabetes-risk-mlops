from pathlib import Path
import sys
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "LLCP2023.XPT"


# --------------------------------------------------
# DATASET CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 10000

EXPECTED_RECORDS = 433323
EXPECTED_COLUMNS = 350

TARGET_COLUMN = "DIABETE4"

SURVEY_COLUMNS = [
    "_LLCPWT",
    "_STSTR",
    "_PSU",
]
# --------------------------------------------------
# DATASET VALIDATION
# --------------------------------------------------

def validate_dataset():

    total_records = 0
    total_columns = None

    target_counts = {}

    target_missing = 0

    survey_missing = {
        column: 0
        for column in SURVEY_COLUMNS
    }

    survey_non_positive = {
        column: 0
        for column in SURVEY_COLUMNS
    }

    print("\nStarting dataset validation...")
    print(f"Dataset: {DATASET_PATH}")
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_PATH}"
        )

    reader = pd.read_sas(
        DATASET_PATH,
        format="xport",
        chunksize=CHUNK_SIZE,
        encoding="infer"
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        if total_columns is None:
            total_columns = len(chunk.columns)

        total_records += len(chunk)

        print(
            f"Processed chunk {chunk_number}: "
            f"{len(chunk)} records"
        )
        # ------------------------------------------
        # TARGET VARIABLE VALIDATION
        # ------------------------------------------
        if TARGET_COLUMN not in chunk.columns:
            raise ValueError(
                f"Target column missing: {TARGET_COLUMN}"
            )

        target_missing += chunk[TARGET_COLUMN].isna().sum()

        counts = chunk[TARGET_COLUMN].value_counts(
            dropna=True
        )

        for value, count in counts.items():
            target_counts[value] = (
                target_counts.get(value, 0) + count
            )
            

        # ------------------------------------------
        # SURVEY DESIGN VALIDATION
        # ------------------------------------------

        for column in SURVEY_COLUMNS:

            if column not in chunk.columns:
                raise ValueError(
                    f"Survey column missing: {column}"
                )

            survey_missing[column] += (
                chunk[column].isna().sum()
            )

            survey_non_positive[column] += (
                (chunk[column].notna()) &
                (chunk[column] <= 0)
            ).sum()

    # ----------------------------------------------
    # FINAL VALIDATION
    # ----------------------------------------------

    validation_errors = []

    if total_records != EXPECTED_RECORDS:
        validation_errors.append(
            f"Record count mismatch: "
            f"expected {EXPECTED_RECORDS}, "
            f"found {total_records}"
        )

    if total_columns != EXPECTED_COLUMNS:
        validation_errors.append(
            f"Column count mismatch: "
            f"expected {EXPECTED_COLUMNS}, "
            f"found {total_columns}"
        )

    expected_target_counts = {
        1.0: 59786,
        2.0: 3253,
        3.0: 358706,
        4.0: 10594,
        7.0: 683,
        9.0: 296,
    }

    if target_counts != expected_target_counts:
        validation_errors.append(
            f"Target distribution mismatch: {target_counts}"
        )

    if target_missing != 5:
        validation_errors.append(
            f"Target missing count mismatch: "
            f"expected 5, found {target_missing}"
        )    

    for column in SURVEY_COLUMNS:

        if survey_missing[column] > 0:
            validation_errors.append(
                f"{column} contains "
                f"{survey_missing[column]} missing values"
            )

        if survey_non_positive[column] > 0:
            validation_errors.append(
                f"{column} contains "
                f"{survey_non_positive[column]} "
                f"non-positive values"
            ) 

    # ----------------------------------------------
    # VALIDATION REPORT
    # ----------------------------------------------

    print("\n" + "=" * 50)
    print("DATASET VALIDATION REPORT")
    print("=" * 50)

    print(f"Total records: {total_records}")
    print(f"Total columns: {total_columns}")

    print("\nTarget distribution:")

    for value, count in sorted(target_counts.items()):
        print(f"  {value}: {count}")

    print(f"  Missing: {target_missing}")

    print("\nSurvey design validation:")

    for column in SURVEY_COLUMNS:
        print(
            f"  {column}: "
            f"missing={survey_missing[column]}, "
            f"non_positive={survey_non_positive[column]}"
        )

    if validation_errors:
        print("\nVALIDATION FAILED")

        for error in validation_errors:
            print(f"  - {error}")

        return False

    print("\nVALIDATION PASSED")
    return True

              
# --------------------------------------------------
# SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    raise SystemExit(
        0 if validate_dataset() else 1
    )