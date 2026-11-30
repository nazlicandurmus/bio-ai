"""Unit and integration tests for the Bio-AI Tumor Morphology ML pipeline."""

import unittest

from src.data_loader import load_and_validate_data, split_train_test
from src.predict import predict_sample
from src.train import build_candidate_pipelines, train_and_benchmark


class TestBioAIPipeline(unittest.TestCase):
    """Verify data integrity, leakage-free splitting, training, and prediction."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.feature_cols, cls.summary = load_and_validate_data(save_csv=False)
        cls.splits = split_train_test(cls.df, cls.feature_cols)

    def test_dataset_schema_and_integrity(self) -> None:
        self.assertEqual(self.summary.n_samples, 569)
        self.assertEqual(self.summary.n_features, 30)
        self.assertEqual(self.summary.missing_values, 0)
        self.assertEqual(self.summary.invalid_physical_rows, 0)
        self.assertSetEqual(set(self.df["target"].unique()), {0, 1})

    def test_stratified_split_preserves_class_ratio(self) -> None:
        train_rate = self.splits["y_train"].mean()
        test_rate = self.splits["y_test"].mean()
        self.assertAlmostEqual(train_rate, test_rate, delta=0.01)
        self.assertEqual(len(self.splits["x_train"]) + len(self.splits["x_test"]), 569)

    def test_candidate_pipelines_end_to_end(self) -> None:
        pipelines = build_candidate_pipelines()
        self.assertIn("Logistic Regression", pipelines)
        self.assertIn("Naive Baseline (Majority)", pipelines)

        payload, fitted, best_name = train_and_benchmark(
            self.splits["x_train"],
            self.splits["y_train"],
            self.splits["x_test"],
            self.splits["y_test"],
            save_artifacts=False,
        )
        self.assertIn(best_name, fitted)
        best_auc = payload["models"][best_name]["test_roc_auc"]
        self.assertGreater(best_auc, 0.95)

    def test_predict_sample_output_structure(self) -> None:
        sample = self.df.iloc[0].to_dict()
        result = predict_sample(sample)
        self.assertIn(result["diagnosis"], {"Benign", "Malignant"})
        self.assertGreaterEqual(result["malignancy_probability"], 0.0)
        self.assertLessEqual(result["malignancy_probability"], 1.0)
        self.assertEqual(len(result["top_morphological_deviations"]), 5)


if __name__ == "__main__":
    unittest.main()
