"""Analyze fixed held-out predictions without fitting or selecting models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BOOTSTRAP = 2000
EPS = 1e-12
MODELS = ("logistic_geometry", "logistic_event", "logistic_full",
          "boosting_event", "boosting_full")
METHODS = ("raw", "platt", "isotonic")
VARIANTS = tuple(f"{model}_{method}" for model in MODELS for method in METHODS)


def losses(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid labels or probabilities.")
    q = np.clip(p, EPS, 1 - EPS)
    return np.column_stack((-y * np.log(q) - (1 - y) * np.log1p(-q), (p - y)**2))


def paired_bootstrap(shots, candidate, reference, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    """Resample whole matches within competitions; weight by sampled shot counts."""
    if n_bootstrap < 2 or shots.empty:
        raise ValueError("Need nonempty shots and at least two bootstrap replicates.")
    if shots[["match_id", "competition_id"]].isna().any().any():
        raise ValueError("Missing match or competition ID.")
    if shots.groupby("match_id")["competition_id"].nunique().gt(1).any():
        raise ValueError("A match belongs to multiple competitions.")
    delta = losses(shots.goal, shots[candidate]) - losses(shots.goal, shots[reference])
    grouped = shots[["competition_id", "match_id"]].assign(
        log_loss=delta[:, 0], brier=delta[:, 1], shots=1
    ).groupby(["competition_id", "match_id"]).sum()
    rng = np.random.default_rng(seed)
    draws = np.zeros((n_bootstrap, 3))
    for _, group in grouped.groupby(level=0):
        values = group[["log_loss", "brier", "shots"]].to_numpy()
        n = len(values)
        # Work in batches to avoid allocating a large resampling matrix.
        for start in range(0, n_bootstrap, 100):
            stop = min(start + 100, n_bootstrap)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=stop - start)
            draws[start:stop] += weights @ values
    intervals = np.quantile(draws[:, :2] / draws[:, 2, None], [.025, .975], axis=0)
    return [{"metric": metric, "difference": float(delta[:, i].mean()),
             "ci_lower": float(intervals[0, i]), "ci_upper": float(intervals[1, i]),
             "shots": len(shots), "matches": len(grouped),
             "single_match_stratum": bool(grouped.groupby(level=0).size().eq(1).any())}
            for i, metric in enumerate(("log_loss", "brier"))]


def comparisons(selected):
    if selected not in VARIANTS:
        raise ValueError("Unknown validation-selected variant.")
    pairs = [("calibration", f"{model}_{method}", f"{model}_raw", "all")
             for model in MODELS for method in METHODS[1:]]
    pairs += [("event_metadata", "logistic_event_raw", "logistic_geometry_raw", "all"),
              ("freeze_frame", "logistic_full_raw", "logistic_event_raw", "all"),
              ("freeze_frame", "boosting_full_raw", "boosting_event_raw", "all"),
              ("nonlinear_model", "boosting_event_raw", "logistic_event_raw", "all"),
              ("nonlinear_model", "boosting_full_raw", "logistic_full_raw", "all"),
              ("provider", selected, "statsbomb_xg", "provider_overlap")]
    return pairs


def compare_variants(predictions, selected, n_bootstrap=N_BOOTSTRAP):
    records = []
    for kind, candidate, reference, scope in comparisons(selected):
        shots = predictions if scope == "all" else predictions.dropna(subset=["statsbomb_xg"])
        if shots.empty:
            continue
        for result in paired_bootstrap(shots, candidate, reference, n_bootstrap):
            records.append(dict(comparison=kind, candidate=candidate, reference=reference,
                                scope=scope, **result))
    return pd.DataFrame(records)


def flag_sparse_bins(bins):
    result = bins.copy()
    result["misses"] = result.shots - result.goals
    result["sparse"] = (result.shots < 20) | (result.goals < 5) | (result.misses < 5)
    result["calibration_gap"] = result.mean_probability - result.observed_rate
    return result


def high_confidence_errors(predictions, selected):
    shots = predictions.copy()
    p = shots[selected]
    shots["probability"] = p
    shots["error_type"] = np.where(shots.goal.eq(1), "low_probability_goal", "high_probability_miss")
    shots["absolute_error"] = abs(p - shots.goal)
    mask = (shots.goal.eq(1) & p.le(.1)) | (shots.goal.eq(0) & p.ge(.9))
    columns = ["shot_id", "match_id", "competition_id", "season_id", "shot_type", "goal",
               "statsbomb_xg", "probability", "error_type", "absolute_error"]
    return shots.loc[mask, columns].sort_values(["absolute_error", "shot_id"], ascending=[False, True])


def analyze(evaluation, output, n_bootstrap=N_BOOTSTRAP):
    summary = json.loads((evaluation / "evaluation_summary.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(evaluation / "test_predictions.csv")
    selected = summary["selected_variant"]
    if predictions.empty or predictions.shot_id.duplicated().any():
        raise ValueError("Expected nonempty predictions with unique shot IDs.")
    if len(predictions) != summary["test_shots"] or int(predictions.goal.sum()) != summary["test_goals"]:
        raise ValueError("Prediction counts differ from the evaluation summary.")
    if predictions.match_id.nunique() != summary["test_matches"] or sorted(predictions.competition_id.unique()) != summary["test_competitions"]:
        raise ValueError("Prediction coverage differs from the evaluation summary.")
    contrasts = compare_variants(predictions, selected, n_bootstrap)
    bins = flag_sparse_bins(pd.read_csv(evaluation / "reliability_bins.csv"))
    errors = high_confidence_errors(predictions, selected)
    output.mkdir(parents=True, exist_ok=True)
    contrasts.to_csv(output / "paired_comparisons.csv", index=False, lineterminator="\n")
    bins.to_csv(output / "calibration_bin_audit.csv", index=False, lineterminator="\n")
    errors.to_csv(output / "high_confidence_errors.csv", index=False, lineterminator="\n")
    error_counts = errors.groupby(["competition_id", "error_type"]).size().rename("errors")
    error_counts.to_csv(output / "high_confidence_error_counts.csv", lineterminator="\n")
    metadata = {"selected_variant": selected, "bootstrap_replicates": n_bootstrap,
                "seed": SEED, "confidence_level": .95, "difference_direction": "candidate_minus_reference",
                "high_confidence_errors": len(errors), "test_shots": len(predictions),
                "provenance": summary["provenance"]}
    (output / "analysis_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis"))
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    print(analyze(args.evaluation, args.output, args.bootstrap).to_string(index=False))


if __name__ == "__main__":
    main()
