import json
import tempfile
import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from unittest.mock import patch

import pandas as pd

from src.data import prepare_dataset as prep


class PreprocessingVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = cls.make_raw_data()

    @staticmethod
    def make_raw_data():
        """Create a small synthetic BRFSS-like dataset."""

        data = {}

        for column in prep.FEATURES:
            data[column] = [1, 2, 3, 4]

        data["_AGE80"] = [50, 65, 70, 80]
        data["SEXVAR"] = [1, 2, 1, 2]

        # Target: Yes, No, Pregnancy-only, Prediabetes.
        data["DIABETE4"] = [1, 3, 2, 4]

        # Special response codes.
        data["GENHLTH"] = [1, 7, 9, 5]
        data["PHYSHLTH"] = [88, 77, 1, 99]
        data["MENTHLTH"] = [88, 99, 77, 2]
        data["EDUCA"] = [9, 1, 2, 6]
        data["INCOME3"] = [77, 99, 1, 11]

        binary_columns = [
            "BPHIGH6", "TOLDHI3", "CVDINFR4",
            "CVDCRHD4", "CVDSTRK3", "ASTHMA3",
            "CHCKDNY2", "HAVARTH4", "EXERANY2",
            "SMOKE100",
        ]

        for column in binary_columns:
            data[column] = [7, 9, 1, 2]

        data["BPHIGH6"] = [7, 9, 4, 1]

        # Alcohol: zero, don't know, refused, weekly code.
        data["ALCDAY4"] = [888, 777, 999, 105]

        # BMI: raw values have two implied decimal places.
        data["_BMI5"] = [3047, 2500, 9999, 1202]

        data["_LLCPWT"] = [1.1, 2.2, 3.3, 4.4]
        data["_STSTR"] = [100, 200, 300, 400]
        data["_PSU"] = [10, 20, 30, 40]

        return pd.DataFrame(data)

    def test_01_feature_and_output_schema(self):
        self.assertEqual(len(prep.FEATURES), 19)
        self.assertEqual(len(set(prep.FEATURES)), 19)
        self.assertEqual(len(prep.OUTPUT_COLUMNS), 23)
        self.assertEqual(
            prep.OUTPUT_COLUMNS,
            prep.FEATURES + ["target"] + prep.SURVEY_COLUMNS,
        )
        self.assertNotIn("_BMI5", prep.SPECIAL_CODES)

    def test_02_target_mapping_and_exclusion(self):
        result = prep.prepare_target(self.raw)

        self.assertEqual(len(result), 2)
        self.assertEqual(result["target"].tolist(), [1, 0])
        self.assertEqual(
            result["target"].dtype,
            "int8",
        )
        self.assertEqual(
            list(result.columns),
            prep.OUTPUT_COLUMNS,
        )

    def test_03_zero_conversions(self):
        result = prep.prepare_chunk(self.raw)

        self.assertEqual(result.loc[0, "PHYSHLTH"], 0)
        self.assertEqual(result.loc[0, "MENTHLTH"], 0)
        self.assertEqual(result.loc[0, "ALCDAY4"], 0)

    def test_04_special_codes_become_missing(self):
        result = prep.prepare_chunk(self.raw)

        checks = [
            ("GENHLTH", 1),
            ("PHYSHLTH", 1),
            ("MENTHLTH", 1),
            ("EDUCA", 0),
            ("INCOME3", 0),
            ("BPHIGH6", 0),
            ("TOLDHI3", 0),
            ("CVDINFR4", 0),
            ("CVDCRHD4", 0),
            ("CVDSTRK3", 0),
            ("ASTHMA3", 0),
            ("CHCKDNY2", 0),
            ("HAVARTH4", 0),
            ("EXERANY2", 0),
            ("SMOKE100", 0),
            ("ALCDAY4", 1),
        ]

        for column, row in checks:
            self.assertTrue(
                pd.isna(result.loc[row, column]),
                f"{column}, row {row} should be missing",
            )

    def test_05_bmi_scaling(self):
        result = prep.prepare_chunk(self.raw)

        self.assertAlmostEqual(result.loc[0, "_BMI5"], 30.47)
        self.assertAlmostEqual(result.loc[1, "_BMI5"], 25.00)

        bmi_data = self.raw.copy()
        bmi_data["DIABETE4"] = [1, 3, 1, 3]

        bmi_result = prep.prepare_chunk(bmi_data)

        # 9999 is not configured as a special missing code.
        self.assertAlmostEqual(bmi_result.loc[2, "_BMI5"], 99.99)

    def test_06_alcohol_codes(self):
        result = prep.prepare_chunk(self.raw)

        self.assertEqual(result.loc[0, "ALCDAY4"], 0)
        self.assertTrue(pd.isna(result.loc[1, "ALCDAY4"]))

        # Test valid monthly and weekly codes independently.
        alcohol_data = self.raw.copy()
        alcohol_data["DIABETE4"] = [1, 3, 1, 3]
        alcohol_data["ALCDAY4"] = [105, 202, 888, 777]

        alcohol_result = prep.prepare_chunk(alcohol_data)

        self.assertEqual(alcohol_result.loc[0, "ALCDAY4"], 105)
        self.assertEqual(alcohol_result.loc[1, "ALCDAY4"], 202)
        self.assertEqual(alcohol_result.loc[2, "ALCDAY4"], 0)
        self.assertTrue(pd.isna(alcohol_result.loc[3, "ALCDAY4"]))

    def test_07_survey_metadata_preserved(self):
        result = prep.prepare_chunk(self.raw)

        self.assertEqual(result.loc[0, "_LLCPWT"], 1.1)
        self.assertEqual(result.loc[1, "_STSTR"], 200)
        self.assertEqual(result.loc[1, "_PSU"], 20)

    def test_08_chunk_reader_configuration(self):
        sentinel = object()

        with patch.object(
            prep.pd,
            "read_sas",
            return_value=sentinel,
        ) as mocked:

            result = prep.read_dataset_in_chunks()

        self.assertIs(result, sentinel)

        kwargs = mocked.call_args.kwargs
        self.assertEqual(kwargs["chunksize"], prep.CHUNK_SIZE)
        self.assertEqual(kwargs["format"], "xport")

    def test_09_existing_output_and_report(self):
        output_path = prep.OUTPUT_DATASET_PATH
        report_path = prep.REPORT_PATH

        self.assertTrue(output_path.is_file())
        self.assertTrue(report_path.is_file())

        with report_path.open(encoding="utf-8") as file:
            report = json.load(file)

        self.assertEqual(report["validation_status"], "PASSED")
        self.assertEqual(
            report["output_columns"],
            prep.OUTPUT_COLUMNS,
        )

        rows = 0
        target_counts = {0: 0, 1: 0}
        missing_counts = {
            column: 0
            for column in prep.FEATURES + prep.SURVEY_COLUMNS
        }
        columns = None

        for chunk in pd.read_csv(
            output_path,
            chunksize=prep.CHUNK_SIZE,
        ):
            rows += len(chunk)

            if columns is None:
                columns = list(chunk.columns)

            counts = chunk["target"].value_counts()
            for target in target_counts:
                target_counts[target] += int(
                    counts.get(target, 0)
                )

            missing = chunk[
                prep.FEATURES + prep.SURVEY_COLUMNS
            ].isna().sum()

            for column in missing_counts:
                missing_counts[column] += int(missing[column])

        self.assertEqual(columns, prep.OUTPUT_COLUMNS)
        self.assertEqual(rows, report["prepared_records"])
        self.assertEqual(rows, prep.EXPECTED_OUTPUT_RECORDS)

        self.assertEqual(
            target_counts,
            {
                0: 358706,
                1: 59786,
            },
        )

        self.assertEqual(
            target_counts,
            {
                int(k): v
                for k, v in report["target_distribution"].items()
            },
        )

        self.assertEqual(
            missing_counts,
            report["missing_values_by_column"],
        )

        self.assertEqual(
            report["output_disk_records_verified"],
            rows,
        )

        for column in prep.SURVEY_COLUMNS:
            self.assertEqual(missing_counts[column], 0)

    def test_10_pipeline_success_with_synthetic_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            output_dir = root / "processed"
            report_dir = root / "reports"

            output_path = output_dir / "test.csv"
            report_path = report_dir / "report.json"

            with (
                patch.object(prep, "validate_input"),
                patch.object(
                    prep,
                    "read_dataset_in_chunks",
                    return_value=iter([self.raw]),
                ),
                patch.object(prep, "PROCESSED_DIR", output_dir),
                patch.object(prep, "REPORT_DIR", report_dir),
                patch.object(prep, "OUTPUT_DATASET_PATH", output_path),
                patch.object(prep, "REPORT_PATH", report_path),
                patch.object(prep, "EXPECTED_INPUT_RECORDS", 4),
                patch.object(prep, "EXPECTED_OUTPUT_RECORDS", 2),
            ):
                report = prep.run_preparation()

            self.assertEqual(report["input_records"], 4)
            self.assertEqual(report["prepared_records"], 2)
            self.assertEqual(report["excluded_records"], 2)
            self.assertEqual(report["chunks_processed"], 1)
            self.assertTrue(output_path.is_file())
            self.assertTrue(report_path.is_file())

    def test_11_pipeline_failure_removes_temporary_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            output_dir = root / "processed"
            report_dir = root / "reports"

            output_dir.mkdir()
            report_dir.mkdir()

            output_path = output_dir / "test.csv"
            report_path = report_dir / "report.json"

            # Existing final output must remain untouched.
            output_path.write_text("existing-output", encoding="utf-8")

            with (
                patch.object(prep, "validate_input"),
                patch.object(
                    prep,
                    "read_dataset_in_chunks",
                    return_value=iter([self.raw]),
                ),
                patch.object(prep, "PROCESSED_DIR", output_dir),
                patch.object(prep, "REPORT_DIR", report_dir),
                patch.object(prep, "OUTPUT_DATASET_PATH", output_path),
                patch.object(prep, "REPORT_PATH", report_path),
                patch.object(prep, "EXPECTED_INPUT_RECORDS", 4),
                patch.object(prep, "EXPECTED_OUTPUT_RECORDS", 99),
            ):
                with self.assertRaises(ValueError):
                    prep.run_preparation()

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "existing-output",
            )

            self.assertFalse(
                output_dir.joinpath("test.csv.tmp").exists()
            )

    def test_12_release_counts_and_configuration(self):
        self.assertEqual(prep.EXPECTED_INPUT_RECORDS, 433323)
        self.assertEqual(prep.EXPECTED_OUTPUT_RECORDS, 418492)

        self.assertEqual(
            prep.EXPECTED_INPUT_RECORDS
            - prep.EXPECTED_OUTPUT_RECORDS,
            14831,
        )

        self.assertEqual(prep.CHUNK_SIZE, 10000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
