"""Small synthetic checks for the saved-model evaluation workflow."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate


class AgeScoreModel:
    n_features_in_ = 17

    def predict_proba(self, features, **kwargs):
        score = features[:, 0].toarray().ravel()
        return np.column_stack([1 - score, score])


class EvaluationTests(unittest.TestCase):
    def test_metrics_at_fixed_threshold(self):
        result = evaluate.evaluate_metrics(
            np.array([0, 0, 1, 1]), np.array([0.1, 0.7, 0.6, 0.9]), 0.5
        )
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 0, 2])
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 1)

    def test_reference_comparison_flags_differences(self):
        rows = evaluate.compare_metrics(
            {"recall": 0.8}, {"recall": 0.7, "partition": "test"}, 1e-6
        )
        self.assertFalse(rows[0]["within_tolerance"])
        self.assertAlmostEqual(rows[0]["absolute_difference"], 0.1)

    def test_evaluation_writes_aligned_test_ids_and_preserves_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            quant, work = root / "quantitative", root / "work"
            for folder in (quant / "data", quant / "configs", quant / "results" / "primary", work):
                folder.mkdir(parents=True)
            cases = pd.DataFrame({
                "caseid": list(range(100, 112)),
                "year": [2024] * 12,
                "age_years": [20, 80, 30, 70] * 3,
                "sex_clean": ["Female"] * 12,
                "drug_count": [5] * 12,
                "serious": [0, 1, 0, 1] * 3,
                "split": ["train"] * 4 + ["validation"] * 4 + ["test"] * 4,
            })
            cases.to_csv(quant / "data" / "full_cohort_case_level_with_splits.csv.gz", index=False)
            identities = ["A", "B", "C", "D", "E"]
            spec = dict(identities=identities, pairs=[[0, 1]], median_age=40,
                        compact_identity_count=5, compact_pair_count=1)
            (quant / "configs" / "features.json").write_text(json.dumps(spec))
            (work / "identities.json").write_text(json.dumps(identities))
            sparse.save_npz(work / "identities.npz", sparse.csr_matrix(np.ones((12, 5))))
            reference = pd.DataFrame([
                dict(experiment="LightGBM", setting="F1", partition=partition,
                     **evaluate.evaluate_metrics(
                         np.array([0, 1, 0, 1]), np.array([0.2, 0.8, 0.3, 0.7]), 0.5
                     ))
                for partition in ("validation", "test")
            ])
            reference_path = quant / "results" / "primary" / "model_metrics.csv"
            reference.to_csv(reference_path, index=False)
            original = reference_path.read_bytes()
            with patch.multiple(evaluate, QUANT=quant, WORK=work, METRICS=reference_path), \
                 patch.object(evaluate.joblib, "load", return_value={
                     "model": AgeScoreModel(), "iterations": 1, "compact": False
                 }):
                self.assertTrue(evaluate.run(batch_size=2))
            predictions = pd.read_csv(work / "held_out_predictions.csv.gz")
            self.assertEqual(predictions.caseid.tolist(), [108, 109, 110, 111])
            np.testing.assert_allclose(predictions.LightGBM, [0.2, 0.8, 0.3, 0.7])
            self.assertEqual(reference_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
