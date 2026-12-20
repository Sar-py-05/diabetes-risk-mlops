
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "LLCP2023.XPT"
)

CHUNK_SIZE = 50000


# --------------------------------------------------
# 2. INITIALIZE STATE STATISTICS
# --------------------------------------------------

state_stats = {}


# --------------------------------------------------
# 3. READ DATASET IN CHUNKS
# --------------------------------------------------

reader = pd.read_sas(
    DATASET_PATH,
    format="xport",
    chunksize=CHUNK_SIZE,
    encoding="infer"
)


for chunk in reader:

    data = chunk[
        ["_STATE", "TOLDHI3", "DIABETE4"]
    ]

    # Group current chunk by state
    for state, group in data.groupby("_STATE"):

        if pd.isna(state):
            continue

        state = int(state)

        # Initialize counters for a new state
        if state not in state_stats:

            state_stats[state] = {
                "total": 0,
                "missing_toldhi3": 0,
                "positive": 0,
                "negative": 0,
                "positive_missing": 0,
                "negative_missing": 0,
            }

        # Get the current state's statistics
        stats = state_stats[state]

        # Total respondents in this state
        stats["total"] += len(group)

        # Total missing TOLDHI3 values
        stats["missing_toldhi3"] += int(
            group["TOLDHI3"].isna().sum()
        )

        # Positive target class: DIABETE4 = 1
        stats["positive"] += int(
            (group["DIABETE4"] == 1).sum()
        )

        # Negative target class: DIABETE4 = 3
        stats["negative"] += int(
            (group["DIABETE4"] == 3).sum()
        )

        # Missing TOLDHI3 among positive cases
        stats["positive_missing"] += int(
            (
                (group["DIABETE4"] == 1)
                & group["TOLDHI3"].isna()
            ).sum()
        )

        # Missing TOLDHI3 among negative cases
        stats["negative_missing"] += int(
            (
                (group["DIABETE4"] == 3)
                & group["TOLDHI3"].isna()
            ).sum()
        )


# --------------------------------------------------
# 4. STATE-LEVEL MISSINGNESS REPORT
# --------------------------------------------------

rows = []

for state, stats in state_stats.items():

    rows.append({
        "state": state,
        "total": stats["total"],
        "missing_toldhi3": stats["missing_toldhi3"],

        "missing_pct": round(
            stats["missing_toldhi3"]
            / stats["total"] * 100,
            2
        ),

        "positive": stats["positive"],
        "negative": stats["negative"],
    })


result = pd.DataFrame(rows)

result = result.sort_values(
    "missing_pct",
    ascending=False
)


print("\nMISSINGNESS BY STATE")
print(result.to_string(index=False))


output = (
    PROJECT_ROOT
    / "reports"
    / "toldhi3_state_missingness.csv"
)

result.to_csv(output, index=False)

print("\nSaved:", output)


# --------------------------------------------------
# 5. MISSINGNESS BY TARGET CLASS WITHIN EACH STATE
# --------------------------------------------------

class_rows = []

for state, stats in state_stats.items():

    # Missing percentage among positive cases
    positive_missing_pct = (
        stats["positive_missing"]
        / stats["positive"] * 100
        if stats["positive"] > 0
        else 0
    )

    # Missing percentage among negative cases
    negative_missing_pct = (
        stats["negative_missing"]
        / stats["negative"] * 100
        if stats["negative"] > 0
        else 0
    )

    class_rows.append({

        "state": state,

        "positive": stats["positive"],

        "positive_missing": stats["positive_missing"],

        "positive_missing_pct": round(
            positive_missing_pct,
            2
        ),

        "negative": stats["negative"],

        "negative_missing": stats["negative_missing"],

        "negative_missing_pct": round(
            negative_missing_pct,
            2
        ),
    })


class_result = pd.DataFrame(class_rows)

class_result = class_result.sort_values(
    "positive_missing_pct",
    ascending=False
)


print("\nMISSINGNESS BY TARGET CLASS WITHIN EACH STATE")
print(class_result.to_string(index=False))


class_output = (
    PROJECT_ROOT
    / "reports"
    / "toldhi3_missingness_by_target.csv"
)

class_result.to_csv(
    class_output,
    index=False
)

print("\nSaved:", class_output)


# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

total_positive = sum(
    stats["positive"]
    for stats in state_stats.values()
)

total_negative = sum(
    stats["negative"]
    for stats in state_stats.values()
)

total_positive_missing = sum(
    stats["positive_missing"]
    for stats in state_stats.values()
)

total_negative_missing = sum(
    stats["negative_missing"]
    for stats in state_stats.values()
)


print("\nOVERALL TARGET-CLASS MISSINGNESS")

print(
    "Positive missingness:",
    round(total_positive_missing / total_positive * 100, 2),
    "%"
)

print(
    "Negative missingness:",
    round(total_negative_missing / total_negative * 100, 2),
    "%"
)

print("\nInvestigation completed successfully.")
