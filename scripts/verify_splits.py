"""
Automated tests for the train/validation/test split pipeline.
"""

import unittest

import pandas as pd

from src.data.split_dataset import (
    EXPECTED_COLUMNS,
    FEATURES,
    TARGET_COLUMN,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    TEST_SIZE,
    validate_dataset,
    create_splits,
    get_target_distribution,
)


class TestDatasetSplitting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Create a deterministic synthetic dataset.
        # It contains 85% negative and 15% positive records.
        records = 1000

        cls.df = pd.DataFrame({
            column: range(records)
            for column in EXPECTED_COLUMNS
        })

        cls.df[TARGET_COLUMN] = (
            [0] * 850
            + [1] * 150
        )

    def test_valid_dataset_passes_validation(self):
        validate_dataset(self.df)

    def test_missing_column_is_rejected(self):
        invalid_df = self.df.drop(columns=[FEATURES[0]])

        with self.assertRaises(ValueError):
            validate_dataset(invalid_df)

    def test_empty_dataset_is_rejected(self):
        empty_df = self.df.iloc[0:0].copy()

        with self.assertRaises(ValueError):
            validate_dataset(empty_df)

    def test_invalid_target_values_are_rejected(self):
        invalid_df = self.df.copy()
        invalid_df.loc[0, TARGET_COLUMN] = 2

        with self.assertRaises(ValueError):
            validate_dataset(invalid_df)

    def test_split_record_counts(self):
        train_df, validation_df, test_df = create_splits(
            self.df
        )

        self.assertEqual(len(train_df), 700)
        self.assertEqual(len(validation_df), 150)
        self.assertEqual(len(test_df), 150)

    def test_splits_have_no_overlapping_source_rows(self):
        train_df, validation_df, test_df = create_splits(
            self.df
        )

        train_indexes = set(train_df.index)
        validation_indexes = set(validation_df.index)
        test_indexes = set(test_df.index)

        self.assertTrue(
            train_indexes.isdisjoint(validation_indexes)
        )

        self.assertTrue(
            train_indexes.isdisjoint(test_indexes)
        )

        self.assertTrue(
            validation_indexes.isdisjoint(test_indexes)
        )

    def test_all_source_rows_are_accounted_for(self):
        train_df, validation_df, test_df = create_splits(
            self.df
        )

        combined_indexes = (
            set(train_df.index)
            | set(validation_df.index)
            | set(test_df.index)
        )

        self.assertEqual(
            combined_indexes,
            set(self.df.index),
        )

    def test_split_is_reproducible(self):
        first_run = create_splits(self.df)
        second_run = create_splits(self.df)

        for first_df, second_df in zip(
            first_run,
            second_run,
        ):
            self.assertEqual(
                first_df.index.tolist(),
                second_df.index.tolist(),
            )

    def test_target_distribution_is_preserved(self):
        train_df, validation_df, test_df = create_splits(
            self.df
        )

        original_rate = self.df[TARGET_COLUMN].mean()

        for split_df in (
            train_df,
            validation_df,
            test_df,
        ):
            split_rate = split_df[TARGET_COLUMN].mean()

            self.assertAlmostEqual(
                split_rate,
                original_rate,
                delta=0.01,
            )

    def test_split_columns_match_expected_schema(self):
        splits = create_splits(self.df)

        for split_df in splits:
            self.assertEqual(
                list(split_df.columns),
                EXPECTED_COLUMNS,
            )

    def test_split_proportions_total_one(self):
        total = (
            TRAIN_SIZE
            + VALIDATION_SIZE
            + TEST_SIZE
        )

        self.assertAlmostEqual(total, 1.0)

    def test_target_distribution_report(self):
        distribution = get_target_distribution(self.df)

        self.assertEqual(distribution["0"]["count"], 850)
        self.assertEqual(distribution["1"]["count"], 150)

        self.assertAlmostEqual(
            distribution["0"]["percentage"],
            85.0,
        )

        self.assertAlmostEqual(
            distribution["1"]["percentage"],
            15.0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
