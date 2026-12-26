"""Evaluate the saved primary LightGBM model on the original validation and test splits.

Run from the repository root after build_features.py has populated work/.
Outputs are written to work/ and never replace the supplied research tables.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from design import transform

WORK = Path("work")
QUANT = Path("quantitative")
METRICS = QUANT / "results" / "primary" / "model_metrics.csv"


def evaluate_metrics(y, probabilities, threshold):
    """Calculate metrics at a threshold chosen before looking at test labels."""
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "threshold": threshold,
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "f2": fbeta_score(y, predicted, beta=2, zero_division=0),
    }


def predict_rows(cases, raw, selected_columns, spec, model, iterations, indices, batch_size):
    """Score ledger rows in order, using the saved feature ordering."""
    probabilities = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        selected = raw[batch][:, selected_columns]
        wide, _, _, _ = transform(cases.iloc[batch], selected, spec)
        if wide.shape[1] != model.n_features_in_:
            raise ValueError("Feature count differs from the saved model")
        probabilities[start : start + len(batch)] = model.predict_proba(
            wide, num_iteration=iterations, num_threads=4
        )[:, 1]
    return probabilities


def compare_metrics(computed, reference, tolerance):
    """Return one row per metric so any differences remain visible."""
    rows = []
    for metric, value in computed.items():
        original = float(reference[metric])
        difference = abs(float(value) - original)
        rows.append({
            "partition": reference["partition"],
            "metric": metric,
            "computed": value,
            "reference": original,
            "absolute_difference": difference,
            "within_tolerance": bool(difference <= tolerance),
        })
    return rows


def run(batch_size=10000, tolerance=1e-6):
    if batch_size < 1 or tolerance < 0:
        raise ValueError("Batch size must be positive and tolerance nonnegative")
    required = [WORK / "identities.npz", WORK / "identities.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing " + ", ".join(missing) + ". Run build_features.py first."
        )

    cases = pd.read_csv(QUANT / "data" / "full_cohort_case_level_with_splits.csv.gz")
    if not cases.caseid.is_unique or cases.caseid.isna().any():
        raise ValueError("Case IDs must be present and unique")
    raw = sparse.load_npz(WORK / "identities.npz").tocsr()
    vocabulary = json.loads((WORK / "identities.json").read_text())
    if raw.shape != (len(cases), len(vocabulary)) or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Identity matrix or vocabulary does not match the ledger dimensions")
    spec = json.loads((QUANT / "configs" / "features.json").read_text())
    lookup = {name: i for i, name in enumerate(vocabulary)}
    missing_features = [name for name in spec["identities"] if name not in lookup]
    if missing_features:
        raise ValueError("Saved feature identities are missing from the rebuilt vocabulary")
    selected_columns = [lookup[name] for name in spec["identities"]]

    reference = pd.read_csv(METRICS)
    reference = reference.loc[
        reference.experiment.eq("LightGBM") & reference.setting.eq("F1")
        & reference.partition.isin(["validation", "test"])
    ].set_index("partition", drop=False)
    if not reference.index.is_unique or set(reference.index) != {"validation", "test"}:
        raise ValueError("Expected one LightGBM F1 reference row per partition")
    threshold = float(reference.loc["validation", "threshold"])
    if not np.isclose(threshold, float(reference.loc["test", "threshold"]), rtol=0, atol=1e-12):
        raise ValueError("Validation and test reference thresholds differ")

    # Load only trusted joblib files. The saved iteration limit is part of the model.
    saved = joblib.load(QUANT / "models" / "LightGBM.joblib")
    if saved["compact"]:
        raise ValueError("The saved LightGBM model unexpectedly uses compact features")
    model, iterations = saved["model"], saved["iterations"]
    summaries, comparisons = [], []
    for partition in ["validation", "test"]:
        indices = np.flatnonzero(cases.split.eq(partition).to_numpy())
        if not len(indices):
            raise ValueError(f"No {partition} cases in the ledger")
        probabilities = predict_rows(
            cases, raw, selected_columns, spec, model, iterations, indices, batch_size
        )
        if not np.isfinite(probabilities).all():
            raise ValueError("Model returned non-finite scores")
        metrics = evaluate_metrics(cases.serious.iloc[indices].to_numpy(), probabilities, threshold)
        summaries.append({"partition": partition, **metrics})
        comparisons.extend(compare_metrics(metrics, reference.loc[partition], tolerance))
        if partition == "test":
            predictions = pd.DataFrame({
                "caseid": cases.caseid.iloc[indices].to_numpy(),
                "LightGBM": probabilities,
            })

    WORK.mkdir(exist_ok=True)
    predictions.to_csv(WORK / "held_out_predictions.csv.gz", index=False)
    pd.DataFrame(summaries).to_csv(WORK / "lightgbm_evaluation.csv", index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(WORK / "lightgbm_reference_comparison.csv", index=False)
    differences = comparison.loc[~comparison.within_tolerance]
    print(f"Evaluated validation and test splits. Outputs are in {WORK}/")
    if not differences.empty:
        print("Some metrics differ from the supplied tables:")
        print(differences.to_string(index=False))
    else:
        print("All compared metrics match the supplied tables within tolerance.")
    return differences.empty


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if metrics differ")
    args = parser.parse_args()
    matches = run(args.batch_size, args.tolerance)
    if args.strict and not matches:
        raise SystemExit(1)
