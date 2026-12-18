"""Extend every model's search with the same follow-up budget, keeping the initial run."""

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV

from src.features import model_inputs
from src.split import SEED, file_hash, load_split
from src.train import CONFIGURATIONS, grouped_folds, make_pipeline, training_rows

# Every configuration receives the same algorithm-specific follow-up grid, so
# feature-set ablations are not confounded by unequal tuning budgets.
TARGETS = tuple(CONFIGURATIONS)


def candidate_grid(name, incumbent):
    """Include the initial winner and a small set of targeted alternatives."""
    if name not in CONFIGURATIONS:
        raise ValueError(f"Not a targeted model: {name}")
    algorithm = CONFIGURATIONS[name][0]
    if algorithm == "logistic":
        # Values between and beyond the initial grid (0.01, 0.1, 1, 10).
        candidates = [{"model__C": c} for c in (0.003, 0.03, 0.3, 3.0, 30.0, 100.0)]
    elif algorithm == "boosting":
        settings = [
            (.05, 300, 15, 0), (.05, 500, 15, 0),
            (.025, 200, 15, 0), (.025, 300, 15, 0), (.025, 500, 15, 0),
            (.05, 200, 7, 0), (.05, 300, 7, 0), (.05, 500, 7, 0),
            (.025, 500, 7, 0), (.05, 200, 15, .1), (.05, 200, 15, 1),
            (.05, 300, 15, .1), (.05, 300, 15, 1),
        ]
        incumbent = {"model__l2_regularization": 0.0, **incumbent}
        candidates = [
            dict(zip(("model__learning_rate", "model__max_iter",
                      "model__max_leaf_nodes", "model__l2_regularization"), values))
            for values in settings
        ]
    else:
        raise ValueError(f"Not a targeted model: {name}")
    unique = [incumbent]
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return [{key: [value] for key, value in params.items()} for params in unique]


def improves(candidate_loss, incumbent_loss):
    return candidate_loss < incumbent_loss - 1e-10


def tune(assigned, original_models, original_results, output_models, output_results,
         provenance, n_jobs=1):
    if output_models.exists() or output_results.exists():
        raise ValueError("Choose fresh output directories; existing runs are not overwritten.")
    if output_models.resolve() == output_results.resolve():
        raise ValueError("Model and result output directories must be distinct.")
    metadata = json.loads((original_models / "training_metadata.json").read_text(encoding="utf-8"))
    if (metadata["provenance"] != provenance or metadata["seed"] != SEED
            or metadata["sklearn_version"] != sklearn.__version__):
        raise ValueError("Original training environment or dataset does not match.")
    train = training_rows(assigned)
    folds = grouped_folds(train, metadata["cv_folds"])
    summary = pd.read_csv(original_results / "training_summary.csv").set_index("model")
    if (not summary.index.is_unique or set(summary.index) != set(CONFIGURATIONS)
            or not summary.training_shots.eq(len(train)).all()
            or not summary.training_matches.eq(train.match_id.nunique()).all()):
        raise ValueError("Original training summary does not match the current training rows.")
    for name, (_, feature_set) in CONFIGURATIONS.items():
        bundle = joblib.load(original_models / f"{name}.joblib")
        if bundle["provenance"] != provenance or bundle["feature_set"] != feature_set:
            raise ValueError(f"Original artifact mismatch: {name}")
        params = json.loads(summary.loc[name, "best_params"])
        actual = bundle["model"].get_params()
        if any(actual.get(key) != value for key, value in params.items()):
            raise ValueError(f"Original hyperparameter mismatch: {name}")

    searches, decisions = {}, []
    for name in TARGETS:
        algorithm, feature_set = CONFIGURATIONS[name]
        previous = summary.loc[name]
        grid = candidate_grid(name, json.loads(previous.best_params))
        pipeline, _ = make_pipeline(algorithm, feature_set)
        print(f"Tuning {name}: {len(grid)} candidates, {len(folds)} folds", flush=True)
        search = GridSearchCV(pipeline, grid, cv=folds, n_jobs=n_jobs,
                              scoring={"log_loss": "neg_log_loss", "brier": "neg_brier_score"},
                              refit="log_loss", error_score="raise", verbose=1)
        search.fit(model_inputs(train, feature_set), train.goal)
        results = pd.DataFrame(search.cv_results_)
        results["mean_cv_log_loss"] = -results["mean_test_log_loss"]
        results["mean_cv_brier"] = -results["mean_test_brier"]
        incumbent_loss = float(results.iloc[0].mean_cv_log_loss)
        if not np.isclose(incumbent_loss, previous.cv_log_loss, rtol=1e-7, atol=1e-9):
            raise ValueError(f"Original CV score could not be reproduced: {name}")
        best_loss = float(-search.best_score_)
        replace = improves(best_loss, incumbent_loss)
        decisions.append({"model": name, "candidates": len(grid),
                          "original_cv_log_loss": float(previous.cv_log_loss),
                          "best_candidate_cv_log_loss": best_loss,
                          "selected_cv_log_loss": best_loss if replace else float(previous.cv_log_loss),
                          "replaced": replace,
                          "selected_params": json.dumps(search.best_params_, sort_keys=True)
                          if replace else previous.best_params})
        searches[name] = (search, results, replace)

    # Keep the first run intact and create a complete second model set.
    shutil.copytree(original_models, output_models)
    shutil.copytree(original_results, output_results)
    for name, (search, results, replace) in searches.items():
        results.to_csv(output_results / f"{name}_targeted_cv.csv", index=False, lineterminator="\n")
        if replace:
            joblib.dump({"model": search.best_estimator_, "feature_set": CONFIGURATIONS[name][1],
                         "provenance": provenance}, output_models / f"{name}.joblib")
            summary.loc[name, "cv_log_loss"] = -search.best_score_
            summary.loc[name, "cv_brier"] = results.iloc[search.best_index_].mean_cv_brier
            summary.loc[name, "best_params"] = json.dumps(search.best_params_, sort_keys=True)
    summary.reset_index().to_csv(output_results / "training_summary.csv", index=False, lineterminator="\n")
    report = pd.DataFrame(decisions)
    report.to_csv(output_results / "tuning_comparison.csv", index=False, lineterminator="\n")
    metadata["targeted_tuning"] = {
        "models": list(TARGETS),
        "selection": "lower grouped CV log-loss than initial winner",
        "original_artifacts": {name: file_hash(original_models / f"{name}.joblib")
                               for name in CONFIGURATIONS},
    }
    (output_models / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--original-models", type=Path, default=Path("models/uncalibrated"))
    parser.add_argument("--original-results", type=Path, default=Path("results/training"))
    parser.add_argument("--models", type=Path, default=Path("models/tuned"))
    parser.add_argument("--results", type=Path, default=Path("results/tuning"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    assigned = load_split(args.features, args.manifest)
    provenance = {"features_sha256": file_hash(args.features), "manifest_sha256": file_hash(args.manifest)}
    report = tune(assigned, args.original_models, args.original_results, args.models,
                  args.results, provenance, args.jobs)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
