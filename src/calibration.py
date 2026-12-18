"""Fit independent probability calibrators and select methods on validation."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.features import model_inputs
from src.split import file_hash, load_split
from src.train import CONFIGURATIONS

METHODS = ("raw", "platt", "isotonic")
EPS = 1e-12


def log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrators(probabilities, labels):
    if len(np.unique(labels)) != 2:
        raise ValueError("Calibration requires goals and misses.")
    # Sigmoid on the model's log-odds, with negligible regularization.
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(log_odds(probabilities), labels)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(probabilities, labels)
    return {"platt": platt, "isotonic": isotonic}


def calibrated_probabilities(probabilities, calibrators, method):
    p = np.asarray(probabilities, dtype=float)
    if method == "raw":
        return p
    if method == "platt":
        return calibrators[method].predict_proba(log_odds(p))[:, 1]
    if method == "isotonic":
        return calibrators[method].predict(p)
    raise ValueError(f"Unknown calibration method: {method}")


def predict_variants(bundle, rows):
    p = bundle["model"].predict_proba(model_inputs(rows, bundle["feature_set"]))[:, 1]
    return {method: calibrated_probabilities(p, bundle["calibrators"], method)
            for method in METHODS}


def probability_scores(labels, probabilities):
    return {"log_loss": float(log_loss(labels, np.clip(probabilities, EPS, 1 - EPS), labels=[0, 1])),
            "brier": float(brier_score_loss(labels, probabilities))}


def development_rows(assigned, partition):
    rows = assigned.loc[assigned.partition.eq(partition) & assigned.is_penalty.eq(0)]
    if rows.goal.nunique() != 2:
        raise ValueError(f"{partition} requires goals and misses.")
    return rows


def calibrate_models(assigned, model_dir, output, results, provenance):
    calibration = development_rows(assigned, "calibration")
    validation = development_rows(assigned, "validation")
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (_, feature_set) in CONFIGURATIONS.items():
        artifact = model_dir / f"{name}.joblib"
        bundle = joblib.load(artifact)
        if bundle["provenance"] != provenance or bundle["feature_set"] != feature_set:
            raise ValueError(f"Training artifact mismatch: {name}")
        p = bundle["model"].predict_proba(model_inputs(calibration, feature_set))[:, 1]
        bundle["calibrators"] = fit_calibrators(p, calibration.goal)
        bundle["training_artifact_sha256"] = file_hash(artifact)
        destination = output / f"{name}.joblib"
        joblib.dump(bundle, destination)
        for method, probabilities in predict_variants(bundle, validation).items():
            records.append({"model": name, "method": method, "shots": len(validation),
                            **probability_scores(validation.goal, probabilities)})
    scores = pd.DataFrame(records).sort_values(["log_loss", "model", "method"])
    scores.to_csv(results / "validation_scores.csv", index=False, lineterminator="\n")
    best = scores.drop_duplicates("model")
    selection = {"provenance": provenance, "selection_metric": "validation_log_loss",
                 "best_overall": best.iloc[0][["model", "method"]].to_dict(),
                 "best_per_model": dict(zip(best.model, best.method)),
                 "calibration_shots": len(calibration), "validation_shots": len(validation),
                 "artifacts": {name: file_hash(output / f"{name}.joblib") for name in CONFIGURATIONS}}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8", newline="\n")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--models", type=Path, default=Path("models/uncalibrated"))
    parser.add_argument("--output", type=Path, default=Path("models/calibrated"))
    parser.add_argument("--results", type=Path, default=Path("results/calibration"))
    args = parser.parse_args()
    assigned = load_split(args.features, args.manifest)
    provenance = {"features_sha256": file_hash(args.features), "manifest_sha256": file_hash(args.manifest)}
    print(calibrate_models(assigned, args.models, args.output, args.results, provenance).to_string(index=False))


if __name__ == "__main__":
    main()
