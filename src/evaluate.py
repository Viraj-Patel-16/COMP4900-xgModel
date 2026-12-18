"""Evaluate frozen xG variants on held-out competitions."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import METHODS, predict_variants, probability_scores
from src.split import file_hash, load_split
from src.train import CONFIGURATIONS

N_BINS = 10


def reliability_bins(labels, probabilities, n_bins=N_BINS):
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if not len(y) or len(y) != len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected aligned, nonempty labels and valid probabilities.")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        mask = bins == i
        n = int(mask.sum())
        rows.append({"bin": i, "lower": i / n_bins, "upper": (i + 1) / n_bins,
                     "shots": n, "goals": int(y[mask].sum()),
                     "mean_probability": float(p[mask].mean()) if n else np.nan,
                     "observed_rate": float(y[mask].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def score_predictions(predictions, variants):
    rows = []
    for scope, subset in [("all", predictions), ("provider_overlap", predictions.dropna(subset=["statsbomb_xg"]))]:
        if subset.empty:
            continue
        groups = [("overall", "all", subset)]
        groups += [("competition", str(cid), g) for cid, g in subset.groupby("competition_id")]
        groups += [("shot_type", str(kind), g) for kind, g in subset.groupby("shot_type", dropna=False)]
        for group_type, group, shots in groups:
            names = variants + (["statsbomb_xg"] if scope == "provider_overlap" else [])
            for name in names:
                rows.append({"scope": scope, "group_type": group_type, "group": group,
                             "variant": name, "shots": len(shots), "goals": int(shots.goal.sum()),
                             "matches": shots.match_id.nunique(),
                             **probability_scores(shots.goal, shots[name])})
    return pd.DataFrame(rows)


def plot_reliability(bins, names, path, title):
    fig, (ax, counts) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name in names:
        data = bins.loc[bins.variant.eq(name) & bins.shots.gt(0)]
        ax.plot(data.mean_probability, data.observed_rate, marker="o", label=name)
        counts.step((data.lower + data.upper) / 2, data.shots, where="mid", label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed goal rate", title=title)
    ax.legend(fontsize=8)
    counts.set(xlim=(0, 1), xlabel="Probability bin", ylabel="Shot count")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(assigned, model_dir, training_dir, output, provenance):
    selection = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    if selection["provenance"] != provenance:
        raise ValueError("Selection provenance mismatch.")
    metadata = json.loads((training_dir / "training_metadata.json").read_text(encoding="utf-8"))
    if metadata["provenance"] != provenance:
        raise ValueError("Training provenance mismatch.")
    test = assigned.loc[assigned.partition.eq("test") & assigned.is_penalty.eq(0)].copy()
    if test.empty:
        raise ValueError("No non-penalty test shots.")
    columns = ["shot_id", "match_id", "competition_id", "season_id", "shot_type", "goal", "statsbomb_xg"]
    predictions = test[columns].copy()
    variants = []
    for name, (_, feature_set) in CONFIGURATIONS.items():
        path = model_dir / f"{name}.joblib"
        if file_hash(path) != selection["artifacts"][name]:
            raise ValueError(f"Calibrated artifact mismatch: {name}")
        bundle = joblib.load(path)
        if bundle["provenance"] != provenance or bundle["feature_set"] != feature_set:
            raise ValueError(f"Bundle provenance mismatch: {name}")
        for method, p in predict_variants(bundle, test).items():
            variant = f"{name}_{method}"
            predictions[variant] = p
            variants.append(variant)
    best = selection["best_overall"]
    preferred = f"{best['model']}_{best['method']}"
    if preferred not in variants:
        raise ValueError("Invalid selected variant.")
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "test_predictions.csv", index=False, lineterminator="\n")
    scores = score_predictions(predictions, variants)
    scores.to_csv(output / "test_scores.csv", index=False, lineterminator="\n")
    reliability = []
    for scope, subset in [("all", predictions), ("provider_overlap", predictions.dropna(subset=["statsbomb_xg"]))]:
        if subset.empty:
            continue
        for name in variants + (["statsbomb_xg"] if scope == "provider_overlap" else []):
            reliability.append(reliability_bins(subset.goal, subset[name]).assign(scope=scope, variant=name))
    bins = pd.concat(reliability, ignore_index=True)
    bins.to_csv(output / "reliability_bins.csv", index=False, lineterminator="\n")
    for name in CONFIGURATIONS:
        plot_reliability(bins.loc[bins.scope.eq("all")], [f"{name}_{m}" for m in METHODS],
                         output / f"reliability_{name}.png", name)
    if predictions.statsbomb_xg.notna().any():
        plot_reliability(bins.loc[bins.scope.eq("provider_overlap")],
                         [preferred, "statsbomb_xg"], output / "reliability_provider.png", "Shared provider test shots")
    penalties = assigned.loc[assigned.partition.eq("test") & assigned.is_penalty.eq(1)].copy()
    penalty_records = []
    probability = metadata["penalty_baseline"]["probability"]
    if len(penalties) and probability is not None:
        for scope, subset in [("all", penalties), ("provider_overlap", penalties.dropna(subset=["statsbomb_xg"]))]:
            if subset.empty:
                continue
            penalty_records.append({"scope": scope, "variant": "training_penalty_rate", "shots": len(subset),
                                    **probability_scores(subset.goal, np.full(len(subset), probability))})
            if scope == "provider_overlap":
                penalty_records.append({"scope": scope, "variant": "statsbomb_xg", "shots": len(subset),
                                        **probability_scores(subset.goal, subset.statsbomb_xg)})
    pd.DataFrame(penalty_records, columns=["scope", "variant", "shots", "log_loss", "brier"]).to_csv(output / "penalty_scores.csv", index=False, lineterminator="\n")
    summary = {"provenance": provenance, "selected_variant": preferred, "test_shots": len(test),
               "test_goals": int(test.goal.sum()), "test_matches": test.match_id.nunique(),
               "test_competitions": sorted(map(int, test.competition_id.unique())),
               "provider_overlap_shots": int(predictions.statsbomb_xg.notna().sum()), "test_penalties": len(penalties)}
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--models", type=Path, default=Path("models/calibrated"))
    parser.add_argument("--training", type=Path, default=Path("models/uncalibrated"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    args = parser.parse_args()
    assigned = load_split(args.features, args.manifest)
    provenance = {"features_sha256": file_hash(args.features), "manifest_sha256": file_hash(args.manifest)}
    scores = evaluate(assigned, args.models, args.training, args.output, provenance)
    print(scores.loc[scores.group_type.eq("overall")].to_string(index=False))


if __name__ == "__main__":
    main()
