from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "LLCP2023.XPT"

CHUNK_SIZE = 50000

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
    "SMOKDAY2",
    "ALCDAY4",
    "_BMI5",
]


def profile_features():

    feature_counts = {
        feature: {} for feature in FEATURES
    }

    total_records = 0

    reader = pd.read_sas(
        DATASET_PATH,
        format="xport",
        chunksize=CHUNK_SIZE,
        encoding="infer"
    )

    for chunk in reader:

        total_records += len(chunk)

        for feature in FEATURES:

            counts = chunk[feature].value_counts(
                dropna=False
            )

            for value, count in counts.items():

                feature_counts[feature][value] = (
                    feature_counts[feature].get(value, 0)
                    + count
                )

    print("\nFEATURE PROFILING REPORT")
    print("Total records:", total_records)

    for feature in FEATURES:

        counts = feature_counts[feature]

        missing = counts.get(float("nan"), 0)

        # Handle NaN keys reliably
        missing = sum(
            count for value, count in counts.items()
            if pd.isna(value)
        )

        unique_values = sum(
            1 for value in counts
            if not pd.isna(value)
        )

        print("\n", "=" * 45)
        print("Feature:", feature)
        print("Missing:", missing)
        print("Unique values:", unique_values)
        print("Most frequent values:")

        sorted_counts = sorted(
            (
                (value, count)
                for value, count in counts.items()
                if not pd.isna(value)
            ),
            key=lambda item: item[1],
            reverse=True
        )

        for value, count in sorted_counts[:10]:
            print(f"  {value}: {count}")


if __name__ == "__main__":
    profile_features()
