# Feature Data Dictionary — CDC BRFSS 2023

## 1. Document Purpose

This document defines the source meaning, response values, special codes, missing-value handling, intended data types, and preprocessing rules for the 19 selected predictor variables in the Diabetes Status Classification project.

It serves as the data interpretation and preprocessing reference for the project.

| Attribute | Value |
|---|---|
| Dataset | CDC BRFSS 2023 |
| Raw dataset | `data/raw/LLCP2023.XPT` |
| Official codebook | `docs/reference/codebook23_llcp-v2-508/USCODE23_LLCP_021924.HTML` |
| Target variable | `DIABETE4` |
| Selected predictors | 19 |
| Survey metadata variables | 3 |
| Preparation implementation | `src/data/prepare_dataset.py` |

**Project objective:** Educational binary classification of self-reported diabetes diagnosis status.

This project is not a clinical diagnostic system and does not predict future diabetes onset.

### 1.1 Verification terminology

- **Codebook verified:** The variable definition, response labels, and relevant special codes have been checked against the CDC 2023 codebook.
- **Raw-data audited:** The observed values and frequencies have been examined in the downloaded BRFSS dataset.
- **Implementation validated:** The preprocessing implementation has been executed and checked against expected data-quality and record-count baselines.

These are separate verification activities. A codebook-verified variable does not automatically mean every possible software failure has been tested.

---

## 2. Selected Feature Inventory

The project currently uses 19 predictor variables.

| No. | Variable | Feature Group | General Meaning |
|---:|---|---|---|
| 1 | `GENHLTH` | General health | General health assessment |
| 2 | `PHYSHLTH` | General health | Number of physically unhealthy days |
| 3 | `MENTHLTH` | General health | Number of mentally unhealthy days |
| 4 | `SEXVAR` | Demographics | Respondent's sex |
| 5 | `_AGE80` | Demographics | Imputed age, top-coded at 80 |
| 6 | `EDUCA` | Demographics | Education level |
| 7 | `INCOME3` | Demographics | Household income category |
| 8 | `BPHIGH6` | Medical history | High blood pressure status |
| 9 | `TOLDHI3` | Medical history | High cholesterol status |
| 10 | `CVDINFR4` | Medical history | Heart attack history |
| 11 | `CVDCRHD4` | Medical history | Coronary heart disease history |
| 12 | `CVDSTRK3` | Medical history | Stroke history |
| 13 | `ASTHMA3` | Medical history | Asthma history |
| 14 | `CHCKDNY2` | Medical history | Kidney disease history |
| 15 | `HAVARTH4` | Medical history | Arthritis history |
| 16 | `EXERANY2` | Lifestyle | Physical activity |
| 17 | `SMOKE100` | Lifestyle | Lifetime cigarette smoking |
| 18 | `ALCDAY4` | Lifestyle | Alcohol consumption frequency |
| 19 | `_BMI5` | Physical measurement | Body Mass Index |

---

## 3. Detailed Feature Data Dictionary

### 3.1 General Health and Demographics

| Variable | Source Meaning / Question | Valid Raw Values | Special Codes | Intended Data Type | Current Preprocessing |
|---|---|---|---|---|---|
| `GENHLTH` | Self-reported general health | 1 Excellent; 2 Very good; 3 Good; 4 Fair; 5 Poor | 7 Don't know; 9 Refused; blank missing | Ordinal categorical | Retain 1–5; 7 and 9 to missing |
| `PHYSHLTH` | Number of days physical health was not good during the past 30 days | 1–30 days | 77 Don't know; 88 None; 99 Refused; blank missing | Numeric count | Convert 88 to 0; 77 and 99 to missing |
| `MENTHLTH` | Number of days mental health was not good during the past 30 days | 1–30 days | 77 Don't know; 88 None; 99 Refused; blank missing | Numeric count | Convert 88 to 0; 77 and 99 to missing |
| `SEXVAR` | Respondent's sex | 1 Male; 2 Female | No additional special response codes documented | Categorical | Retain 1 and 2 |
| `_AGE80` | Imputed age in years, top-coded at 80 | 18–80; 80 represents age 80 or older | No additional special response codes observed | Numeric | Retain as numeric |
| `EDUCA` | Educational attainment | 1 Never attended/only kindergarten; 2 Grades 1–8; 3 Grades 9–11; 4 Grade 12/GED; 5 College 1–3 years; 6 College 4+ years | 9 Refused; blank missing | Ordinal categorical | Retain 1–6; 9 to missing |
| `INCOME3` | Household income category | 1–11, from less than $10,000 through $200,000 or more | 77 Don't know; 99 Refused; blank missing | Ordinal categorical | Retain 1–11; 77 and 99 to missing |

### 3.2 Health Conditions and Medical History

| Variable | Source Meaning / Question | Valid Raw Values | Special Codes | Intended Data Type | Current Preprocessing |
|---|---|---|---|---|---|
| `BPHIGH6` | Whether respondent has been told they have high blood pressure | 1 Yes; 2 Yes, only during pregnancy; 3 No; 4 Borderline/pre-hypertensive/elevated | 7 Don't know; 9 Refused; blank missing | Categorical | Retain 1–4; 7 and 9 to missing |
| `TOLDHI3` | Whether respondent has ever been told by a health professional that their cholesterol is high | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `CVDINFR4` | History of heart attack | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `CVDCRHD4` | History of angina or coronary heart disease | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `CVDSTRK3` | History of stroke | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `ASTHMA3` | Whether respondent has ever been told they have asthma | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `CHCKDNY2` | History of kidney disease | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `HAVARTH4` | History of arthritis | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |

### 3.3 Lifestyle and Behavioral Factors

| Variable | Source Meaning / Question | Valid Raw Values | Special Codes | Intended Data Type | Current Preprocessing |
|---|---|---|---|---|---|
| `EXERANY2` | Any physical activity or exercise during the past 30 days | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `SMOKE100` | Whether respondent has smoked at least 100 cigarettes in their lifetime | 1 Yes; 2 No | 7 Don't know; 9 Refused; blank missing | Binary categorical | Retain 1 and 2; 7 and 9 to missing |
| `ALCDAY4` | Frequency of alcoholic beverage consumption | 101–107 days per week; 201–230 days in past 30 days | 777 Don't know; 888 No drinks in past 30 days; 999 Refused; blank missing | Frequency-coded variable | Convert 888 to 0; 777 and 999 to missing; retain valid source codes |

### 3.4 Physical Measurement

| Variable | Source Meaning / Question | Valid Raw Values | Special Codes | Intended Data Type | Current Preprocessing |
|---|---|---|---|---|---|
| `_BMI5` | Body Mass Index (BMI), stored with two implied decimal places | 1–9999 | Blank represents Don't know/Refused/Missing | Continuous numeric | Divide raw value by 100; do not treat 9999 as a special code |

---

## 4. Target Variable Definition

**Target variable:** `DIABETE4`

The project uses a binary target derived from self-reported diabetes status.

| Raw Value | CDC Meaning | Project Treatment |
|---:|---|---|
| 1 | Yes | Positive class: 1 |
| 2 | Pregnancy-only diabetes | Exclude |
| 3 | No | Negative class: 0 |
| 4 | Prediabetes / borderline | Exclude |
| 7 | Don't know / Not Sure | Exclude |
| 9 | Refused | Exclude |
| Missing | Missing / No response | Exclude |

### 4.1 Binary mapping

```python
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 3

# Raw DIABETE4:
# 1 -> target 1
# 3 -> target 0
# All other values -> excluded
```

### 4.2 Validated target counts

The following counts were established from the downloaded BRFSS 2023 dataset.

| Category | Records |
|---|---:|
| Diabetes (raw value 1) | 59,786 |
| No diabetes (raw value 3) | 358,706 |
| Pregnancy-only (raw value 2) | 3,253 |
| Prediabetes/borderline (raw value 4) | 10,594 |
| Don't know (raw value 7) | 683 |
| Refused (raw value 9) | 296 |
| Missing | 5 |
| **Total input records** | **433,323** |
| **Retained modeling records** | **418,492** |
| **Excluded records** | **14,831** |

These are dataset-version-specific validation baselines, not universal assumptions for future BRFSS releases.

The resulting positive-class prevalence is approximately 14.29%.

Because the target is imbalanced, model evaluation must not rely on accuracy alone. Precision, recall, F1-score, ROC-AUC, and PR-AUC should be considered.

---

## 5. Survey Metadata Variables

Three survey-design variables are retained in the prepared dataset.

They are not ordinary model predictors.

| Variable | Meaning | Purpose |
|---|---|---|
| `_LLCPWT` | Final landline and cellular telephone survey weight | Survey-weighted analysis |
| `_STSTR` | Stratum identifier | Complex survey design |
| `_PSU` | Primary Sampling Unit | Complex survey design |

These fields are retained for possible survey-aware analysis and reporting.

Their presence does not automatically make ordinary machine-learning evaluation representative of the BRFSS population. Appropriate survey-aware methods must be considered separately.

---

## 6. Current Preprocessing Configuration

This section describes the rules implemented in `src/data/prepare_dataset.py`.

### 6.1 Special-code configuration

The current implementation uses the following configuration:

```python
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
```

Important:

- `_BMI5` is intentionally excluded from this configuration.
- `9999` is a codebook-valid `_BMI5` value.
- Blank source values remain missing.
- The implementation should not silently accept unexpected response codes. Future automated validation should explicitly detect them.

### 6.2 Zero conversions

The current implementation uses:

```python
ZERO_CONVERSIONS = {
    "PHYSHLTH": [88],
    "MENTHLTH": [88],
    "ALCDAY4": [888],
}
```

Interpretation:

| Variable | Raw Value | Meaning | Processed Value |
|---|---:|---|---:|
| `PHYSHLTH` | 88 | No physically unhealthy days | 0 |
| `MENTHLTH` | 88 | No mentally unhealthy days | 0 |
| `ALCDAY4` | 888 | No drinks in the past 30 days | 0 |

These are meaningful zero values, not missing observations.

### 6.3 BMI transformation

The CDC variable `_BMI5` stores BMI with two implied decimal places.

The preprocessing implementation divides the raw value by 100.

Example:

```text
Raw value:       3047
Processed value: 30.47
```

The codebook defines 1–9999 as valid values. Therefore, 9999 must not be treated as a special missing-value code.

Blank source values remain missing.

### 6.4 Alcohol frequency handling

`ALCDAY4` has two different frequency encodings:

- 101–107: Number of days per week.
- 201–230: Number of days in the past 30 days.
- 777: Don't know / Not sure.
- 888: No drinks in the past 30 days.
- 999: Refused.
- Blank: Missing.

Current implementation:

- Converts 888 to zero.
- Converts 777 and 999 to missing.
- Retains valid weekly and monthly source-coded values.

**Important modeling consideration:** The weekly and monthly codes do not form one continuous numeric scale. The raw values must not be used as an ordinary continuous predictor without a documented transformation or categorical encoding.

A future modeling stage may derive a normalized frequency feature, but that would be a separate, documented transformation.

---

## 7. Preprocessing Principles

The project follows these principles:

1. Preserve the original raw dataset.
2. Verify source response codes against the official CDC codebook.
3. Convert verified nonresponse codes to missing values.
4. Preserve legitimate zero values.
5. Do not drop records solely because predictor values are missing.
6. Fit imputers and encoders using training data only.
7. Keep survey metadata separate from ordinary model predictors.
8. Apply transformations consistently across training and inference.
9. Record preprocessing decisions and data-quality results in reports.
10. Version the dataset and preprocessing rules.
11. Validate input columns before starting full processing.
12. Detect unexpected response codes instead of silently accepting them.
13. Avoid target leakage during feature engineering and model evaluation.
14. Keep raw source data separate from processed modeling data.

---

## 8. Codebook and Raw-Data Audit Status

The following selected variables have undergone codebook review and raw-data inspection.

| Variable | Codebook Definition / Labels | Response Codes | Raw Data Audit | Status |
|---|---|---|---|---|
| `GENHLTH` | Checked | Checked | Checked | Verified |
| `PHYSHLTH` | Checked | Checked | Checked | Verified |
| `MENTHLTH` | Checked | Checked | Checked | Verified |
| `SEXVAR` | Checked | Checked | Checked | Verified |
| `_AGE80` | Checked | Checked | Checked | Verified |
| `EDUCA` | Checked | Checked | Checked | Verified |
| `INCOME3` | Checked | Checked | Checked | Verified |
| `BPHIGH6` | Checked | Checked | Checked | Verified |
| `TOLDHI3` | Checked | Checked | Checked | Verified |
| `CVDINFR4` | Checked | Checked | Checked | Verified |
| `CVDCRHD4` | Checked | Checked | Checked | Verified |
| `CVDSTRK3` | Checked | Checked | Checked | Verified |
| `ASTHMA3` | Checked | Checked | Checked | Verified |
| `CHCKDNY2` | Checked | Checked | Checked | Verified |
| `HAVARTH4` | Checked | Checked | Checked | Verified |
| `EXERANY2` | Checked | Checked | Checked | Verified |
| `SMOKE100` | Checked | Checked | Checked | Verified |
| `ALCDAY4` | Checked | Checked | Checked | Verified |
| `_BMI5` | Checked | Checked | Checked | Verified |

**Audit evidence:**

- Official CDC BRFSS 2023 codebook.
- `reports/codebook_audit.json`
- `reports/codebook_audit.md`
- `reports/` raw feature audit outputs.
- `src/data/audit_codebook.py`
- `src/data/audit_raw_features.py`

Note: Automated extraction of HTML labels can contain formatting artifacts. The official CDC codebook remains the authoritative reference for exact question wording and response definitions.

---

## 9. Project File References

| File / Directory | Responsibility |
|---|---|
| `docs/dataset_card.md` | Dataset identity, source, scope, and limitations |
| `docs/feature_data_dictionary.md` | Feature definitions and preprocessing contract |
| `src/data/validate_dataset.py` | Raw dataset validation |
| `src/data/profile_candidate_features.py` | Candidate feature profiling |
| `src/data/audit_codebook.py` | Codebook audit |
| `src/data/audit_raw_features.py` | Raw feature value and frequency audit |
| `src/data/prepare_dataset.py` | Chunk-based dataset preparation |
| `reports/` | Data-quality, audit, and preparation reports |
| `data/raw/` | Original BRFSS source data |
| `data/processed/` | Generated modeling dataset |

---

## 10. Preparation Pipeline Validation

The initial full-dataset preparation run completed successfully.

| Validation | Expected / Observed Result |
|---|---|
| Input records | 433,323 |
| Prepared records | 418,492 |
| Excluded records | 14,831 |
| Processing chunks | 44 |
| Output columns | 23 |
| Target class 0 | 358,706 |
| Target class 1 | 59,786 |
| Survey metadata missing values | 0 |
| Output CSV row count | 418,492 |
| Preparation report status | PASSED |

The generated artifacts are:

- `data/processed/diabetes_modeling_dataset.csv`
- `reports/preparation_report.json`

The output CSV was independently read in chunks and its row count, target distribution, and missing-value counts were compared against the preparation report.

**Validation status:** Initial full-run validation passed.

**Outstanding engineering work:** Automated unit tests, edge-case tests, failure-path tests, and reproducibility tests are still required before treating the preparation module as fully production-hardened.

---

## 11. Completion Criteria

The feature data dictionary and preprocessing contract are considered complete when:

- All 19 selected features have been checked against the official CDC codebook.
- Question meanings and response labels are documented.
- Valid response values are documented.
- Special and nonresponse codes are documented.
- Legitimate zero conversions are documented.
- Numeric transformations are documented.
- Modeling data types are justified.
- The preprocessing implementation matches the documented rules.
- Automated tests validate the preprocessing behavior.
- The preparation pipeline produces reproducible output.
- Changes to the dataset or preprocessing rules are version-controlled.

**Current status:** Feature selection, codebook review, raw-data audit, initial preprocessing implementation, and full-dataset preparation validation are complete.

**Next activity:** Implement automated preprocessing tests, resolve any test failures, and commit the verified data-preparation milestone before starting model training.
