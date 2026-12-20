
from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "LLCP2023.XPT"
REPORT_DIR = PROJECT_ROOT / "reports"

CHUNK_SIZE = 50000
TARGET = "DIABETE4"

POSITIVE_CLASS = 1
NEGATIVE_CLASS = 3

FEATURES = [
    "GENHLTH", "PHYSHLTH", "MENTHLTH",
    "SEXVAR", "_AGE80", "EDUCA", "INCOME3",
    "BPHIGH6", "TOLDHI3",
    "CVDINFR4", "CVDCRHD4", "CVDSTRK3",
    "ASTHMA3", "CHCKDNY2", "HAVARTH4",
    "EXERANY2", "SMOKE100", "ALCDAY4", "_BMI5",
]

# Codes requiring special treatment.
# Codes such as 88 and 888 represent meaningful responses.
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
    "_BMI5": [9999],
}

def update_counts(counter, series):

    counts = series.value_counts(dropna=True)

    for value, count in counts.items():

        key = float(value)

        counter[key] = counter.get(key, 0) + int(count)


def assess_data_quality():

    feature_counts = {f: {} for f in FEATURES}
    missing_counts = {f: 0 for f in FEATURES}

    class_missing = {
        f: {1: 0, 3: 0} for f in FEATURES
    }

    class_special = {
        f: {1: {}, 3: {}} for f in FEATURES
    }

    class_rows = {1: 0, 3: 0}

    target_counts = {}
    target_missing = 0
    total_records = 0

    reader = pd.read_sas(
        DATASET_PATH,
        format="xport",
        chunksize=CHUNK_SIZE,
        encoding="infer"
    )

    for chunk in reader:

        total_records += len(chunk)

        target = chunk[TARGET]

        target_missing += int(target.isna().sum())

        for value, count in target.value_counts().items():
            target_counts[float(value)] = (
                target_counts.get(float(value), 0) + int(count)
            )

        for class_code in [POSITIVE_CLASS, NEGATIVE_CLASS]:
            mask = target == class_code
            class_rows[class_code] += int(mask.sum())

        for feature in FEATURES:

            series = chunk[feature]

            missing_counts[feature] += int(series.isna().sum())
            update_counts(feature_counts[feature], series)

            for class_code in [POSITIVE_CLASS, NEGATIVE_CLASS]:

                class_series = series.loc[target == class_code]

                class_missing[feature][class_code] += int(
                    class_series.isna().sum()
                )

                special_codes = SPECIAL_CODES.get(feature, [])

                for code in special_codes:

                    count = int((class_series == code).sum())

                    current = class_special[feature][class_code]
                    current[code] = current.get(code, 0) + count

    # Build feature-quality report
    rows = []

    for feature in FEATURES:

        counts = feature_counts[feature]
        special_codes = SPECIAL_CODES.get(feature, [])

        special_count = sum(
            counts.get(float(code), 0)
            for code in special_codes
        )

        valid_count = (
            total_records
            - missing_counts[feature]
            - special_count
        )

        unique_valid = sum(
            1 for value in counts
            if value not in special_codes
        )

        row = {
            "feature": feature,
            "total_rows": total_records,
            "missing_count": missing_counts[feature],
            "missing_pct": round(
                missing_counts[feature] / total_records * 100, 2
            ),
            "special_code_counts": json.dumps({
                str(code): counts.get(float(code), 0)
                for code in special_codes
            }),
            "valid_count": valid_count,
            "unique_valid_values": unique_valid,
        }

        for class_code in [POSITIVE_CLASS, NEGATIVE_CLASS]:

            prefix = (
                "positive" if class_code == POSITIVE_CLASS
                else "negative"
            )

            rows_count = class_rows[class_code]
            missing = class_missing[feature][class_code]

            row[f"{prefix}_rows"] = rows_count
            row[f"{prefix}_missing"] = missing
            row[f"{prefix}_missing_pct"] = round(
                missing / rows_count * 100, 2
            ) if rows_count else 0

            row[f"{prefix}_special_codes"] = json.dumps(
                class_special[feature][class_code]
            )

        rows.append(row)

    quality_df = pd.DataFrame(rows)

    # Target distribution report
    target_rows = []

    for code, count in sorted(target_counts.items()):

        target_rows.append({
            "target_code": int(code),
            "count": count,
            "percentage": round(count / total_records * 100, 2)
        })

    target_rows.append({
        "target_code": "MISSING",
        "count": target_missing,
        "percentage": round(target_missing / total_records * 100, 2)
    })

    target_df = pd.DataFrame(target_rows)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    quality_df.to_csv(
        REPORT_DIR / "feature_quality_summary.csv",
        index=False
    )

    target_df.to_csv(
        REPORT_DIR / "target_distribution.csv",
        index=False
    )

    print("\nDATA QUALITY ASSESSMENT")
    print("Total records:", total_records)
    print("Positive class:", class_rows[POSITIVE_CLASS])
    print("Negative class:", class_rows[NEGATIVE_CLASS])
    print("Missing target:", target_missing)

    print("\nFEATURE QUALITY SUMMARY")
    print(quality_df[
        ["feature", "missing_count", "missing_pct",
         "valid_count", "unique_valid_values"]
    ].to_string(index=False))

    print("\nReports saved in:", REPORT_DIR)


if __name__ == "__main__":
    assess_data_quality()

