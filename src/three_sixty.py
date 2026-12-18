"""StatsBomb 360 extension: shot features from 360 frames and a matched-subset experiment.

The 360 product attaches to selected events a freeze frame of every player in
the broadcast camera's view and the polygon of the visible pitch area. This
module joins those frames to the extracted shots (and to each shot's key pass)
and tests whether the added context improves held-out probability scores on
the shots that have a 360 frame. It reuses the frozen split, model pipelines,
hyperparameter grids and bootstrap of the main experiment.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.analysis import paired_bootstrap
from src.calibration import probability_scores
from src.data_loader import DATA_REVISION, DEFAULT_SOURCE, git, read_json, verify_source
from src.evaluate import calibration_metrics
from src.features import (FEATURE_SETS, FLOAT_FORMAT, GOAL_WIDTH, GOAL_Y, PITCH_LENGTH,
                          PITCH_WIDTH, THREE_SIXTY_FEATURES, in_shooting_cone, model_inputs)
from src.split import SEED, file_hash, load_split
from src.train import grouped_folds, make_pipeline

PRESSURE_RADIUS_M = 3.0
CONE_GRID = 12  # barycentric grid resolution for the visible share of the cone
CONFIGURATIONS_360 = {
    "logistic_full": ("logistic", "full"),
    "logistic_full360": ("logistic", "full360"),
    "boosting_full": ("boosting", "full"),
    "boosting_full360": ("boosting", "full360"),
}
# Contrasts on the 360 test subset. "_all" models are trained on every training
# shot; the others only on training shots that have a 360 frame.
CONTRASTS = [
    ("360_features_subset_training", "logistic_full360", "logistic_full"),
    ("360_features_subset_training", "boosting_full360", "boosting_full"),
    ("360_features_all_training", "logistic_full360_all", "logistic_full_all"),
    ("360_features_all_training", "boosting_full360_all", "boosting_full_all"),
    ("training_size", "boosting_full_all", "boosting_full"),
    ("released_model", "boosting_full360_all", "released_boosting_full"),
    ("provider", "boosting_full360_all", "statsbomb_xg"),
    ("provider", "released_boosting_full", "statsbomb_xg"),
]
CONTRASTS_ALL_TEST = [
    ("360_features_all_training", "logistic_full360_all", "logistic_full_all"),
    ("360_features_all_training", "boosting_full360_all", "boosting_full_all"),
]


def download(source):
    """Add the 360 folder to the pinned sparse checkout of the open data."""
    verify_source(source)
    git("-C", source, "sparse-checkout", "add", "/data/three-sixty/")
    git("-C", source, "checkout", "--detach", DATA_REVISION)
    verify_source(source)


def to_metres(location):
    """Scale StatsBomb coordinates to the standard pitch without bounds checks.

    360 frames can place players slightly off the pitch, so values outside the
    120 x 80 rectangle are kept rather than rejected.
    """
    x, y = map(float, location[:2])
    return x * PITCH_LENGTH / 120, y * PITCH_WIDTH / 80


def polygon_points(flat):
    """Convert StatsBomb's flat [x1, y1, x2, y2, ...] polygon to metric vertices."""
    if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
        return None
    return [to_metres(flat[i:i + 2]) for i in range(0, len(flat), 2)]


def polygon_area(points):
    xs, ys = np.array(points).T
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2)


def inside_polygon(px, py, points):
    """Ray-casting point-in-polygon test (boundary points may fall either way)."""
    inside = False
    n = len(points)
    for i in range(n):
        (x1, y1), (x2, y2) = points[i], points[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            cross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < cross:
                inside = not inside
    return inside


def cone_visible_fraction(x, y, points):
    """Share of the shot-to-goalposts triangle that lies in the visible area."""
    corners = np.array([(x, y), (PITCH_LENGTH, GOAL_Y - GOAL_WIDTH / 2),
                        (PITCH_LENGTH, GOAL_Y + GOAL_WIDTH / 2)])
    # Strictly interior sample points, so a goal line on the polygon edge still counts.
    samples = []
    for i in range(CONE_GRID):
        for j in range(CONE_GRID - i):
            a, b = (i + 1 / 3) / CONE_GRID, (j + 1 / 3) / CONE_GRID
            samples.append(np.array([a, b, 1 - a - b]) @ corners)
    return float(np.mean([inside_polygon(px, py, points) for px, py in samples]))


def shot_frame_features(shot_location, frame):
    """Features from the 360 frame attached to the shot event itself."""
    x, y = to_metres(shot_location)
    points = polygon_points(frame.get("visible_area"))
    opponents = [to_metres(p["location"]) for p in frame.get("freeze_frame", [])
                 if not p.get("teammate") and not p.get("keeper")]
    return {
        "visible_area_m2": polygon_area(points) if points else np.nan,
        "cone_visible_fraction": cone_visible_fraction(x, y, points) if points else np.nan,
        "goal_side_opponents_360": sum(px > x for px, _ in opponents),
        "pressure_opponents_360": sum(np.hypot(px - x, py - y) <= PRESSURE_RADIUS_M
                                      for px, py in opponents),
        "cone_opponents_360": sum(in_shooting_cone(x, y, px, py) for px, py in opponents),
    }


def key_pass_features(pass_event, frame):
    """Defensive shape at the moment of the key pass, from that pass's 360 frame."""
    bx, _ = to_metres(pass_event["location"])
    opponents = [to_metres(p["location"]) for p in frame.get("freeze_frame", [])
                 if not p.get("teammate") and not p.get("keeper")]
    return {"keypass_goal_side_opponents_360": sum(px > bx for px, _ in opponents)}


def match_features(events, frames):
    """Rows for every non-shootout shot in one match that has 360 coverage."""
    by_id = {event["id"]: event for event in events}
    frame_by_event = {frame["event_uuid"]: frame for frame in frames}
    rows = []
    for event in events:
        if (event.get("type") or {}).get("name") != "Shot" or event.get("period") == 5:
            continue
        row = {"shot_id": event["id"], "has_shot_frame": event["id"] in frame_by_event,
               **dict.fromkeys(THREE_SIXTY_FEATURES, np.nan)}
        if row["has_shot_frame"] and isinstance(event.get("location"), list):
            row.update(shot_frame_features(event["location"], frame_by_event[event["id"]]))
        key_pass = by_id.get((event.get("shot") or {}).get("key_pass_id"))
        if key_pass is not None and key_pass["id"] in frame_by_event and isinstance(key_pass.get("location"), list):
            row.update(key_pass_features(key_pass, frame_by_event[key_pass["id"]]))
        rows.append(row)
    return rows


def build_features(source):
    """Return the 360 feature table, the number of matches used and unreadable files.

    A 360 file that is not valid JSON at the pinned revision is listed and
    skipped; its shots then count as having no 360 frame.
    """
    data = source / "data"
    rows, matches, unreadable = [], 0, []
    for path in sorted((data / "three-sixty").glob("*.json")):
        events_path = data / "events" / path.name
        if not events_path.is_file():
            continue
        try:
            frames = read_json(path)
        except json.JSONDecodeError:
            unreadable.append(path.name)
            continue
        matches += 1
        rows += match_features(read_json(events_path), frames)
    table = pd.DataFrame(rows, columns=["shot_id", "has_shot_frame", *THREE_SIXTY_FEATURES])
    if table.shot_id.duplicated().any():
        raise ValueError("Duplicate shot IDs in 360 features.")
    return table, matches, unreadable


def subset(assigned, extra):
    """Non-penalty shots with a 360 shot frame, carrying every model input."""
    merged = assigned.merge(extra, on="shot_id", how="left", validate="one_to_one")
    keep = merged.has_shot_frame.eq(True) & merged.is_penalty.eq(0)
    return merged.loc[keep].reset_index(drop=True)


def scores_for(rows, probabilities, partition, variant):
    return {"partition": partition, "variant": variant, "shots": len(rows),
            "goals": int(rows.goal.sum()), "matches": rows.match_id.nunique(),
            **probability_scores(rows.goal, probabilities),
            **calibration_metrics(rows.goal, probabilities)}


def fit_configurations(train, suffix, model_dir, provenance, n_jobs=1):
    """Grid-search every 360 configuration on one training set with the main grids."""
    folds = grouped_folds(train)
    fitted, cv_rows = {}, []
    for base, (algorithm, feature_set) in CONFIGURATIONS_360.items():
        name = f"{base}{suffix}"
        pipeline, grid = make_pipeline(algorithm, feature_set)
        search = GridSearchCV(pipeline, grid, cv=folds, n_jobs=n_jobs,
                              scoring={"log_loss": "neg_log_loss", "brier": "neg_brier_score"},
                              refit="log_loss", error_score="raise")
        search.fit(model_inputs(train, feature_set), train.goal)
        fitted[name] = (search.best_estimator_, feature_set)
        joblib.dump({"model": search.best_estimator_, "feature_set": feature_set,
                     "provenance": provenance}, model_dir / f"{name}.joblib")
        cv_rows.append({"model": name, "feature_set": feature_set, "training_shots": len(train),
                        "training_matches": train.match_id.nunique(),
                        "cv_log_loss": -search.best_score_,
                        "cv_brier": -search.cv_results_["mean_test_brier"][search.best_index_],
                        "best_params": json.dumps(search.best_params_, sort_keys=True)})
    return fitted, cv_rows


def predict(rows, fitted, released):
    rows = rows.copy()
    for name, (model, feature_set) in fitted.items():
        rows[name] = model.predict_proba(model_inputs(rows, feature_set))[:, 1]
    rows["released_boosting_full"] = released.predict_proba(model_inputs(rows, "full"))[:, 1]
    return rows


def run_experiment(rows, all_rows, released, model_dir, output, provenance, n_jobs=1):
    """Train on the 360 subset only and on all training shots, then score the 360 test subset.

    ``rows`` holds the non-penalty shots with a 360 shot frame; ``all_rows`` holds
    every non-penalty shot, with the 360 columns missing where no frame exists.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    subset_models, cv_subset = fit_configurations(rows.loc[rows.partition.eq("train")], "",
                                                  model_dir, provenance, n_jobs)
    all_models, cv_all = fit_configurations(all_rows.loc[all_rows.partition.eq("train")], "_all",
                                            model_dir, provenance, n_jobs)
    pd.DataFrame(cv_subset + cv_all).to_csv(output / "cv_summary.csv", index=False, lineterminator="\n")
    fitted = {**subset_models, **all_models}

    records, tables = [], {}
    for partition in ("validation", "test"):
        part = predict(rows.loc[rows.partition.eq(partition)], fitted, released)
        for variant in [*fitted, "released_boosting_full", "statsbomb_xg"]:
            records.append({"scope": "360_subset", **scores_for(part, part[variant], partition, variant)})
        tables[partition] = part
    # Models trained on all shots are also scored on every test shot, to check that
    # adding the (mostly missing) 360 columns does not harm shots without a frame.
    full_test = predict(all_rows.loc[all_rows.partition.eq("test")], all_models, released)
    for variant in [*all_models, "released_boosting_full", "statsbomb_xg"]:
        records.append({"scope": "all_test_shots", **scores_for(full_test, full_test[variant], "test", variant)})
    scores = pd.DataFrame(records)
    scores.to_csv(output / "scores.csv", index=False, lineterminator="\n")

    contrasts = []
    for scope, predictions, pairs in [("360_subset", tables["test"], CONTRASTS),
                                      ("all_test_shots", full_test, CONTRASTS_ALL_TEST)]:
        for kind, candidate, reference in pairs:
            for result in paired_bootstrap(predictions, candidate, reference):
                contrasts.append({"scope": scope, "comparison": kind, "candidate": candidate,
                                  "reference": reference, **result})
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(output / "paired_comparisons.csv", index=False, lineterminator="\n")
    return scores, contrasts


def summarize_subset(assigned, rows):
    records = []
    for partition, group in assigned.loc[assigned.is_penalty.eq(0)].groupby("partition"):
        chosen = rows.loc[rows.partition.eq(partition)]
        records.append({"partition": partition, "non_penalty_shots": len(group),
                        "shots_with_360_frame": len(chosen), "goals_with_360_frame": int(chosen.goal.sum()),
                        "matches_with_360_frame": chosen.match_id.nunique(),
                        "competitions": " ".join(map(str, sorted(chosen.competition_id.unique())))})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="add the 360 folder to the data checkout first")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--extra", type=Path, default=Path("data/processed/three_sixty_features.csv"))
    parser.add_argument("--released", type=Path, default=Path("release/models/calibrated/boosting_full.joblib"))
    parser.add_argument("--models", type=Path, default=Path("models/three_sixty"))
    parser.add_argument("--output", type=Path, default=Path("results/three_sixty"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.download:
        download(args.source)
    else:
        verify_source(args.source)

    extra, matches, unreadable = build_features(args.source)
    args.extra.parent.mkdir(parents=True, exist_ok=True)
    extra.to_csv(args.extra, index=False, lineterminator="\n", float_format=FLOAT_FORMAT)

    assigned = load_split(args.features, args.manifest)
    provenance = {"features_sha256": file_hash(args.features), "manifest_sha256": file_hash(args.manifest),
                  "three_sixty_sha256": file_hash(args.extra)}
    bundle = joblib.load(args.released)
    if {k: bundle["provenance"][k] for k in ("features_sha256", "manifest_sha256")} != {
            k: provenance[k] for k in ("features_sha256", "manifest_sha256")}:
        raise ValueError("Released model was trained on different inputs.")
    rows = subset(assigned, extra)
    all_rows = assigned.loc[assigned.is_penalty.eq(0)].merge(extra, on="shot_id", how="left",
                                                             validate="one_to_one")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize_subset(assigned, rows)
    summary.to_csv(args.output / "subset_summary.csv", index=False, lineterminator="\n")
    scores, contrasts = run_experiment(rows, all_rows, bundle["model"], args.models, args.output,
                                       provenance, args.jobs)
    meta = {"dataset_revision": DATA_REVISION, "matches_with_360_files": matches,
            "unreadable_360_files": unreadable,
            "shots_in_360_matches": len(extra), "shots_with_shot_frame": int(extra.has_shot_frame.sum()),
            "seed": SEED, "pressure_radius_m": PRESSURE_RADIUS_M, "provenance": provenance,
            "feature_set_full360": list(FEATURE_SETS["full360"])}
    (args.output / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(summary.to_string(index=False))
    print(scores.loc[scores.partition.eq("test"), ["scope", "variant", "shots", "log_loss", "brier",
                                                    "roc_auc", "calibration_slope"]].to_string(index=False))
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    main()
