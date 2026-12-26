
"""
Reusable preprocessing components for the diabetes risk ML pipeline.

All preprocessing transformations are fitted on training data only.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. FEATURE GROUPS
# --------------------------------------------------

NUMERICAL_FEATURES = [
    "_AGE80",
    "_BMI5",
    "PHYSHLTH",
    "MENTHLTH",
]

CATEGORICAL_FEATURES = [
    "GENHLTH",
    "SEXVAR",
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
]


# --------------------------------------------------
# 2. NUMERICAL PREPROCESSING
# --------------------------------------------------

def build_numerical_pipeline():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )


# --------------------------------------------------
# 3. CATEGORICAL PREPROCESSING
# --------------------------------------------------

def build_categorical_pipeline():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )


# --------------------------------------------------
# 4. COMBINED PREPROCESSOR
# --------------------------------------------------

def build_preprocessor():

    numerical_pipeline = build_numerical_pipeline()

    categorical_pipeline = build_categorical_pipeline()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor

