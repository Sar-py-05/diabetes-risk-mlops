
# Dataset Card — CDC BRFSS 2023

## 1. Dataset Identity

- Dataset: Behavioral Risk Factor Surveillance System (BRFSS)
- Year: 2023
- Publisher: US Centers for Disease Control and Prevention (CDC)
- Dataset type: Public health surveillance survey
- Primary source: https://www.cdc.gov/brfss/annual_data/annual_2023.html

## 2. Dataset Characteristics
- Records: 433,323
- Variables: 350
- Data format selected: SAS Transport (.XPT)
- Extracted file: LLCP2023.XPT
- Extracted file size: 1,205,554,400 bytes

## 3. Intended ML Objective

Build an educational binary classification model using selected
BRFSS survey features to classify respondents' self-reported
diabetes diagnosis status.

This is not a clinical diagnostic system or a validated
future-onset diabetes prediction model.

## 4. Target Variable — DIABETE4

- Variable: DIABETE4
- Positive class (1): Yes, diagnosed with diabetes
- Negative class (0): No reported diabetes diagnosis
- Source code 1: Mapped to target class 1
- Source code 3: Mapped to target class 0
- Source code 2: Diabetes only during pregnancy — excluded
- Source code 4: Prediabetes or borderline diabetes — excluded
- Source codes 7 and 9: Don't know and refused — excluded
- Missing responses: Excluded

### Initial Binary Classification Population

- Positive records: 59,786
- Negative records: 358,706
- Total included records: 418,492
- Excluded records: 14,831
- Positive class prevalence: Approximately 14.29%

The target represents self-reported diabetes diagnosis status,
not future diabetes onset or clinical risk.

The initial binary target definition is a project modelling
decision, based on the official BRFSS codebook.

## 5. Data Quality Considerations

- Missing and refused responses
- Survey skip patterns
- Special numeric codes
- Categorical encoding
- Class imbalance
- Potentially inconsistent responses
- Feature leakage

## 6. Survey and Statistical Considerations

- Responses are self-reported.
- BRFSS uses a complex sampling design.
- Survey weights must be considered when interpreting
  population-level estimates.
- Survey weights and sampling design require separate
  consideration in model development and evaluation.

## 7. Ethical and Usage Limitations

- This dataset represents US survey respondents, not all
  populations.
- Associations do not establish causation.
- Model outputs must not be used for clinical decisions.
- Sensitive demographic features require careful review.
- Dataset licensing and applicable usage conditions must
  be documented before redistribution.

## 8. Provenance

- Original publisher: CDC
- Dataset: 2023 BRFSS Annual Survey
- Download URL: https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip
- Archive filename: LLCP2023XPT.zip
- Extracted filename: LLCP2023.XPT
- Archive Last-Modified: 10 September 2024
- Download date: To be recorded
- Archive SHA256: d1ab80e4806a1d07bd3e40ec78c971ad9ff920f3ea5f6049780aeaa41ff31f43
- Data format: SAS Transport (.XPT)
- Validated records: 433,323
- Validated columns: 350

Note: The SHA256 checksum above identifies the downloaded
ZIP archive, not the extracted XPT file.

## 9. Processing History

### Stage 1 — Dataset Acquisition

- Downloaded CDC BRFSS 2023 SAS Transport archive.
- Verified ZIP archive integrity.
- Extracted LLCP2023.XPT.
- Confirmed extracted file size: 1,205,554,400 bytes.

### Stage 2 — Initial Dataset Validation

- Validation script: src/data/validate_dataset.py
- Processing method: Pandas chunk-based reading.
- Chunk size: 10,000 records.
- Total chunks processed: 44.
- Total records validated: 433,323.
- Total columns validated: 350.
- DIABETE4 distribution matched the official codebook.
- DIABAGE4 distribution matched the official codebook.
- Survey design columns checked: _LLCPWT, _STSTR, _PSU.
- No missing or non-positive values found in these three columns.
- Validation result: PASSED.
- Observed execution time: Approximately 5 seconds.

### Pending Processing

- Target transformation.
- Feature selection.
- Missing-value and special-code analysis.
- Data leakage review.
- Feature engineering.
- Train/validation/test split.

- Collection methods: Landline and cellular telephone surveys
- Geographic coverage: Participating US states and territories
- Observed execution time: Approximately 5 seconds
  (single observed run; environment-dependent).

## 10. Project Status

Dataset acquisition and initial structural validation completed.

Target variable and survey-design columns verified against
the downloaded dataset and official codebook.

Feature engineering and model preparation not yet started.

