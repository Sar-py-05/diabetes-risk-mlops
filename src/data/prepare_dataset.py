
from pathlib import Path
import json
import sys

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "LLCP2023.XPT"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DATASET_PATH = (
    PROCESSED_DIR / "diabetes_modeling_dataset.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_PATH = REPORT_DIR / "preparation_report.json"


# --------------------------------------------------
# 2. DATASET CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 10000

TARGET_COLUMN = "DIABETE4"

POSITIVE_CLASS = 1
NEGATIVE_CLASS = 3

EXPECTED_INPUT_RECORDS = 433323

EXPECTED_OUTPUT_RECORDS = 418492


# --------------------------------------------------
# 3. APPROVED MODEL FEATURES
# --------------------------------------------------

FEATURES = [
    "GENHLTH",
    "PHYSHLTH",
    "MENTHLTH",
    "SEXVAR",
    "_AGE80",
    "EDUCA",
    "INCOME3",
    "BPHIGH6",
    "TOLDHI3",
    "CVDINFR4",
    "CVDCRHD4",
    "CVDSTRK3",
    "ASTHMA3",
    "CHCKDNY2",
    "HAVARTH4",
    "EXERANY2",
    "SMOKE100",
    "ALCDAY4",
    "_BMI5",
]


# --------------------------------------------------
# 4. SURVEY DESIGN COLUMNS
# --------------------------------------------------

SURVEY_COLUMNS = [
    "_LLCPWT",
    "_STSTR",
    "_PSU",
]


# --------------------------------------------------
# 5. OUTPUT COLUMN ORDER
# --------------------------------------------------

OUTPUT_COLUMNS = FEATURES + [
    "target",
] + SURVEY_COLUMNS

# --------------------------------------------------
# 6. INPUT VALIDATION
# --------------------------------------------------

def validate_input():

    if not RAW_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATASET_PATH}"
        )

    if RAW_DATASET_PATH.stat().st_size == 0:
        raise ValueError("Raw dataset file is empty.")

    required_columns = (
        [TARGET_COLUMN]
        + FEATURES
        + SURVEY_COLUMNS
    )

    reader = pd.read_sas(
        RAW_DATASET_PATH,
        format="xport",
        chunksize=1,
        encoding="infer",
    )

    first_chunk = next(reader, None)

    if first_chunk is None:
        raise ValueError("The dataset contains no records.")

    missing_columns = [
        column
        for column in required_columns
        if column not in first_chunk.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    print("Input validation passed.")
    print(f"Raw dataset: {RAW_DATASET_PATH}")
    print(f"Required columns found: {len(required_columns)}")

# --------------------------------------------------
# 7. CHUNKED DATASET READER
# --------------------------------------------------

def read_dataset_in_chunks():

    return pd.read_sas(
        RAW_DATASET_PATH,
        format="xport",
        chunksize=CHUNK_SIZE,
        encoding="infer",
    )    

# --------------------------------------------------
# 8. TARGET PREPARATION
# --------------------------------------------------

def prepare_target(chunk):

    valid_target_mask = chunk[TARGET_COLUMN].isin(
        [POSITIVE_CLASS, NEGATIVE_CLASS]
    )

    prepared_chunk = chunk.loc[
        valid_target_mask,
        FEATURES + SURVEY_COLUMNS
    ].copy()

    prepared_chunk["target"] = (
        chunk.loc[valid_target_mask, TARGET_COLUMN]
        .map({
            POSITIVE_CLASS: 1,
            NEGATIVE_CLASS: 0,
        })
        .astype("int8")
    )

    return prepared_chunk[OUTPUT_COLUMNS]

# --------------------------------------------------
# 9. SPECIAL VALUE CONFIGURATION
# --------------------------------------------------

SPECIAL_CODES = {
    "GENHLTH": [7, 9],
    "PHYSHLTH": [77, 99],
    "MENTHLTH": [77, 99],
    "EDUCA": [9],
    "INCOME3": [77, 99],
    "BPHIGH6": [7, 9],
    "TOLDHI3": [7, 9],
    "CVDINFR4": [7, 9],
    "CVDCRHD4": [7, 9],
    "CVDSTRK3": [7, 9],
    "ASTHMA3": [7, 9],
    "CHCKDNY2": [7, 9],
    "HAVARTH4": [7, 9],
    "EXERANY2": [7, 9],
    "SMOKE100": [7, 9],
    "ALCDAY4": [777, 999],
}

ZERO_CONVERSIONS = {
    "PHYSHLTH": [88],
    "MENTHLTH": [88],
    "ALCDAY4": [888],
}

# --------------------------------------------------
# 10. FEATURE CLEANING
# --------------------------------------------------

def clean_features(prepared_chunk):

    cleaned_chunk = prepared_chunk.copy()

    # Convert special zero codes first.
    for column, zero_codes in ZERO_CONVERSIONS.items():

        cleaned_chunk[column] = (
            cleaned_chunk[column].mask(
                cleaned_chunk[column].isin(zero_codes),
                0,
            )
        )

    # Convert invalid / non-response codes to missing.
    for column, special_codes in SPECIAL_CODES.items():

        cleaned_chunk[column] = (
            cleaned_chunk[column].mask(
                cleaned_chunk[column].isin(special_codes)
            )
        )

    # Convert BMI from hundredths to standard BMI units.
    cleaned_chunk["_BMI5"] = (
        cleaned_chunk["_BMI5"] / 100
    )

    return cleaned_chunk

# --------------------------------------------------
# 11. COMPLETE CHUNK PREPARATION
# --------------------------------------------------

def prepare_chunk(chunk):

    prepared_chunk = prepare_target(chunk)

    cleaned_chunk = clean_features(prepared_chunk)

    return cleaned_chunk[OUTPUT_COLUMNS]


# --------------------------------------------------
# 12. COMPLETE DATASET PREPARATION PIPELINE
# --------------------------------------------------

def run_preparation():

    print("\nStarting dataset preparation...\n")

    # Validate the raw input before processing.
    validate_input()

    # Create output directories.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first.
    # The existing final dataset remains untouched until success.
    temporary_output_path = OUTPUT_DATASET_PATH.with_suffix(
        ".csv.tmp"
    )

    input_records = 0
    prepared_records = 0
    excluded_records = 0
    chunks_processed = 0

    missing_counts = {
        column: 0 for column in FEATURES + SURVEY_COLUMNS
    }

    target_counts = {
        0: 0,
        1: 0,
    }

    first_write = True

    try:

        for chunk_number, raw_chunk in enumerate(
            read_dataset_in_chunks(),
            start=1,
        ):

            chunks_processed += 1

            current_input_records = len(raw_chunk)
            input_records += current_input_records

            # Prepare target and clean features.
            prepared_chunk = prepare_chunk(raw_chunk)

            current_prepared_records = len(prepared_chunk)
            prepared_records += current_prepared_records

            excluded_records += (
                current_input_records - current_prepared_records
            )

            # Count missing values after preprocessing.
            chunk_missing = prepared_chunk[
                FEATURES + SURVEY_COLUMNS
            ].isna().sum()

            for column in missing_counts:
                missing_counts[column] += int(
                    chunk_missing[column]
                )

            # Count target classes.
            chunk_targets = prepared_chunk["target"].value_counts()

            for target_value in target_counts:
                target_counts[target_value] += int(
                    chunk_targets.get(target_value, 0)
                )

            # Append the current chunk to the temporary CSV.
            if current_prepared_records > 0:

                prepared_chunk.to_csv(
                    temporary_output_path,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False,
                )

                first_write = False

            print(
                f"Chunk {chunk_number}: "
                f"input={current_input_records:,}, "
                f"prepared={current_prepared_records:,}"
            )

        # --------------------------------------------------
        # 13. FINAL PROCESSING VALIDATION
        # --------------------------------------------------

        if prepared_records == 0:
            raise ValueError("No records were prepared.")

        if input_records != EXPECTED_INPUT_RECORDS:
            raise ValueError(
                f"Unexpected input count: {input_records:,}; "
                f"expected {EXPECTED_INPUT_RECORDS:,}"
            )

        if prepared_records != EXPECTED_OUTPUT_RECORDS:
            raise ValueError(
                f"Unexpected prepared count: {prepared_records:,}; "
                f"expected {EXPECTED_OUTPUT_RECORDS:,}"
            )

        if sum(target_counts.values()) != prepared_records:
            raise ValueError("Target distribution count mismatch.")

        if target_counts[0] + target_counts[1] != prepared_records:
            raise ValueError("Invalid target class distribution.")

        # --------------------------------------------------
        # 14. VERIFY THE WRITTEN CSV
        # --------------------------------------------------

        disk_records = 0
        disk_columns = None

        for disk_chunk in pd.read_csv(
            temporary_output_path,
            chunksize=CHUNK_SIZE,
        ):

            disk_records += len(disk_chunk)

            if disk_columns is None:
                disk_columns = list(disk_chunk.columns)

        if disk_records != prepared_records:
            raise ValueError(
                f"CSV row count mismatch: {disk_records:,}"
            )

        if disk_columns != OUTPUT_COLUMNS:
            raise ValueError(
                "Output CSV column order does not match "
                "the expected schema."
            )

        # Publish the completed dataset only after validation.
        temporary_output_path.replace(OUTPUT_DATASET_PATH)

        # --------------------------------------------------
        # 15. GENERATE PREPARATION REPORT
        # --------------------------------------------------

        report = {
            "dataset": "CDC BRFSS 2023",
            "source_file": str(RAW_DATASET_PATH),
            "output_file": str(OUTPUT_DATASET_PATH),
            "chunk_size": CHUNK_SIZE,
            "chunks_processed": chunks_processed,
            "input_records": input_records,
            "prepared_records": prepared_records,
            "excluded_records": excluded_records,
            "target_distribution": {
                "0": target_counts[0],
                "1": target_counts[1],
            },
            "missing_values_by_column": missing_counts,
            "output_columns": OUTPUT_COLUMNS,
            "output_disk_records_verified": disk_records,
            "validation_status": "PASSED",
        }

        temporary_report_path = REPORT_PATH.with_suffix(
            ".json.tmp"
        )

        temporary_report_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8",
        )

        temporary_report_path.replace(REPORT_PATH)

        # --------------------------------------------------
        # 16. FINAL SUMMARY
        # --------------------------------------------------

        print("\n" + "=" * 55)
        print("DATASET PREPARATION COMPLETED")
        print("=" * 55)

        print(f"Chunks processed : {chunks_processed:,}")
        print(f"Input records    : {input_records:,}")
        print(f"Prepared records: {prepared_records:,}")
        print(f"Excluded records: {excluded_records:,}")
        print(f"Target 0         : {target_counts[0]:,}")
        print(f"Target 1         : {target_counts[1]:,}")

        print(f"\nOutput dataset: {OUTPUT_DATASET_PATH}")
        print(f"Preparation report: {REPORT_PATH}")

        print("\nValidation status: PASSED")

        return report

    except Exception:

        if temporary_output_path.exists():
            temporary_output_path.unlink()

        raise


# --------------------------------------------------
# 17. SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    run_preparation()
