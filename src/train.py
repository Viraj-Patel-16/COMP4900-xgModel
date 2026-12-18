"""Tune and fit the uncalibrated xG models using training matches only."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.features import CATEGORICAL_FEATURES, FEATURE_SETS, model_inputs
from src.split import SEED, file_hash, load_split

# Continuous inputs that receive additive cubic spline terms in the logistic model.
SPLINE_FEATURES = ("distance_m", "angle_rad", "keeper_distance_m", "keeper_depth_m",
                   "keeper_lateral_offset_m", "nearest_defender_m")
SPLINE_KNOTS = 5

CONFIGURATIONS = {
    "logistic_geometry": ("logistic", "geometry"),
    "logistic_event": ("logistic", "event"),
    "logistic_full": ("logistic", "full"),
    "boosting_event": ("boosting", "event"),
    "boosting_full": ("boosting", "full"),
}


def logistic_numeric_transformers(numeric):
    """Additive cubic splines for continuous inputs; flags and counts stay linear."""
    smooth = [c for c in numeric if c in SPLINE_FEATURES]
    linear = [c for c in numeric if c not in SPLINE_FEATURES]
    transformers = []
    if smooth:
        transformers.append(("spline", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("spline", SplineTransformer(n_knots=SPLINE_KNOTS, degree=3, extrapolation="linear")),
            ("scale", StandardScaler()),
        ]), smooth))
    if linear:
        transformers.append(("linear", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), linear))
    # Missingness indicators are kept outside the splines.
    transformers.append(("missing", MissingIndicator(error_on_new=False), numeric))
    return transformers


def make_pipeline(algorithm, feature_set):
    columns = FEATURE_SETS[feature_set]
    categorical = [c for c in columns if c in CATEGORICAL_FEATURES]
    numeric = [c for c in columns if c not in categorical]
    if algorithm == "logistic":
        transformers = logistic_numeric_transformers(numeric)
    else:
        transformers = [("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True,
                                     keep_empty_features=True)),
        ]), numeric)]
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if algorithm == "logistic":
        estimator = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED)
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    elif algorithm == "boosting":
        estimator = HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)
        grid = {"model__learning_rate": [0.05, 0.1],
                "model__max_leaf_nodes": [15, 31],
                "model__max_iter": [100, 200]}
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([("preprocess", ColumnTransformer(transformers)),
                     ("model", estimator)]), grid


def training_rows(assigned):
    train = assigned.loc[assigned["partition"].eq("train")].copy()
    primary = train.loc[train["is_penalty"].eq(0)].copy()
    if primary["goal"].nunique() != 2:
        raise ValueError("Training requires goals and misses among non-penalty shots.")
    return primary


def grouped_folds(train, n_splits=5):
    if n_splits < 2 or train["match_id"].nunique() < n_splits:
        raise ValueError("Not enough training matches for grouped cross-validation.")
    folds = list(GroupKFold(n_splits=n_splits).split(train, train["goal"], train["match_id"]))
    for fit, score in folds:
        if train.iloc[fit]["goal"].nunique() != 2 or train.iloc[score]["goal"].nunique() != 2:
            raise ValueError("Every grouped fold must contain goals and misses.")
    return folds


def fit_models(assigned, model_dir, result_dir, n_splits=5, n_jobs=1, provenance=None):
    train = training_rows(assigned)
    folds = grouped_folds(train, n_splits)
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, (algorithm, feature_set) in CONFIGURATIONS.items():
        inputs = model_inputs(train, feature_set)
        pipeline, grid = make_pipeline(algorithm, feature_set)
        search = GridSearchCV(pipeline, grid, cv=folds, n_jobs=n_jobs,
                              scoring={"log_loss": "neg_log_loss", "brier": "neg_brier_score"},
                              refit="log_loss", error_score="raise")
        search.fit(inputs, train["goal"])
        joblib.dump({"model": search.best_estimator_, "feature_set": feature_set,
                     "provenance": provenance}, model_dir / f"{name}.joblib")
        results = pd.DataFrame(search.cv_results_)
        results["mean_cv_log_loss"] = -results["mean_test_log_loss"]
        results["mean_cv_brier"] = -results["mean_test_brier"]
        results.to_csv(result_dir / f"{name}_cv.csv", index=False, lineterminator="\n")
        summary.append({"model": name, "feature_set": feature_set,
                        "training_shots": len(train), "training_matches": train["match_id"].nunique(),
                        "cv_log_loss": -search.best_score_,
                        "cv_brier": -results.loc[search.best_index_, "mean_test_brier"],
                        "best_params": json.dumps(search.best_params_, sort_keys=True)})
    summary = pd.DataFrame(summary)
    summary.to_csv(result_dir / "training_summary.csv", index=False, lineterminator="\n")
    penalties = assigned.loc[assigned["partition"].eq("train") & assigned["is_penalty"].eq(1)]
    # Separate constant penalty model with Laplace smoothing.
    penalty = {"training_shots": len(penalties), "training_goals": int(penalties["goal"].sum()),
               "probability": float((penalties["goal"].sum() + 1) / (len(penalties) + 2)) if len(penalties) else None}
    metadata = {"seed": SEED, "cv_folds": n_splits, "sklearn_version": sklearn.__version__,
                "provenance": provenance, "penalty_baseline": penalty}
    (model_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--models", type=Path, default=Path("models/uncalibrated"))
    parser.add_argument("--results", type=Path, default=Path("results/training"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    assigned = load_split(args.features, args.manifest)
    provenance = {"features_sha256": file_hash(args.features), "manifest_sha256": file_hash(args.manifest)}
    print(fit_models(assigned, args.models, args.results, n_jobs=args.jobs,
                     provenance=provenance).to_string(index=False))


if __name__ == "__main__":
    main()
