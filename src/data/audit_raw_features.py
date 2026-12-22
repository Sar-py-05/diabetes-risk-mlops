import pandas as pd
from collections import Counter

FEATURES = [
    "GENHLTH",
    "PHYSHLTH",
    "MENTHLTH",
    "SEXVAR",
    "EDUCA",
    "INCOME3",
    "TOLDHI3",
    "CVDINFR4",
    "CVDCRHD4",
    "CVDSTRK3",
    "ASTHMA3",
    "CHCKDNY2",
    "HAVARTH4",
    "EXERANY2",
    "SMOKE100",
    "_BMI5",
]

counts = {column: Counter() for column in FEATURES}
missing = Counter()
minimum = {}
maximum = {}

for chunk in pd.read_sas(
    "data/raw/LLCP2023.XPT",
    format="xport",
    encoding="infer",
    chunksize=10000,
):
    for column in FEATURES:
        series = chunk[column]

        missing[column] += int(series.isna().sum())

        valid = series.dropna()

        if not valid.empty:
            minimum[column] = min(
                minimum.get(column, float("inf")),
                valid.min()
            )
            maximum[column] = max(
                maximum.get(column, float("-inf")),
                valid.max()
            )

            counts[column].update(
                valid.value_counts().to_dict()
            )

for column in FEATURES:
    print(f"\n{'=' * 55}")
    print(column)
    print("=" * 55)

    print("Missing:", f"{missing[column]:,}")
    print("Distinct values:", len(counts[column]))
    print("Minimum:", minimum.get(column))
    print("Maximum:", maximum.get(column))

    if column == "_BMI5":
        print("9999 count:", counts[column].get(9999.0, 0))
        print("Zero count:", counts[column].get(0.0, 0))
        continue

    for value, count in sorted(counts[column].items()):
        print(f"{value:>12} : {count:,}")
