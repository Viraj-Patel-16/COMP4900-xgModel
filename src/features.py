"""Build pre-shot features and define the model input columns."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32
GOAL_Y = PITCH_WIDTH / 2

GEOMETRY_FEATURES = ("distance_m", "angle_rad")
CATEGORICAL_FEATURES = ("body_part", "technique", "shot_type")
EVENT_FEATURES = GEOMETRY_FEATURES + CATEGORICAL_FEATURES + (
    "first_time", "under_pressure",
)
FRAME_FEATURES = (
    "keeper_distance_m", "keeper_depth_m", "keeper_lateral_offset_m",
    "defenders_in_cone", "nearest_defender_m",
)
# Optional StatsBomb 360 context, built by src.three_sixty; not part of features.csv.
THREE_SIXTY_FEATURES = (
    "visible_area_m2", "cone_visible_fraction", "goal_side_opponents_360",
    "pressure_opponents_360", "cone_opponents_360", "keypass_goal_side_opponents_360",
)
FEATURE_SETS = {
    "geometry": GEOMETRY_FEATURES,
    "event": EVENT_FEATURES,
    "full": EVENT_FEATURES + FRAME_FEATURES,
    "full360": EVENT_FEATURES + FRAME_FEATURES + THREE_SIXTY_FEATURES,
}
FLOAT_FORMAT = "%.10g"
METADATA = ("shot_id", "match_id", "competition_id", "season_id",
            "competition_name", "season_name", "is_penalty", "goal", "statsbomb_xg")


def metric_location(location):
    """Convert StatsBomb's normalized pitch to an assumed 105 x 68 m pitch."""
    if not isinstance(location, (list, tuple)) or len(location) < 2:
        raise ValueError("Expected two pitch coordinates.")
    x, y = map(float, location[:2])
    if not (0 <= x <= 120 and 0 <= y <= 80):
        raise ValueError("Location outside the StatsBomb pitch.")
    return x * PITCH_LENGTH / 120, y * PITCH_WIDTH / 80


def shot_geometry(x, y):
    dx = PITCH_LENGTH - x
    dy = y - GOAL_Y
    distance = math.hypot(dx, dy)
    # Angle between the vectors from the shot to the two goalposts.
    angle = math.atan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2)**2)
    if dx == 0 and abs(dy) == GOAL_WIDTH / 2:
        angle = 0.0  # Degenerate shot exactly at a goalpost.
    return {"distance_m": distance, "angle_rad": angle}


def in_shooting_cone(x, y, px, py):
    """Test whether a point lies inside the triangle from shot to goalposts."""
    depth = PITCH_LENGTH - x
    if depth <= 0 or not x <= px <= PITCH_LENGTH:
        return False
    fraction = (px - x) / depth
    lower = y + fraction * (GOAL_Y - GOAL_WIDTH / 2 - y)
    upper = y + fraction * (GOAL_Y + GOAL_WIDTH / 2 - y)
    return lower - 1e-9 <= py <= upper + 1e-9


def frame_features(x, y, raw_frame):
    result = dict.fromkeys(FRAME_FEATURES, np.nan)
    if isinstance(raw_frame, str):
        try:
            raw_frame = json.loads(raw_frame)
        except json.JSONDecodeError:
            return result
    if not isinstance(raw_frame, list) or not raw_frame:
        return result

    defenders, keepers = [], []
    valid_players = 0
    for player in raw_frame:
        if not isinstance(player, dict) or not isinstance(player.get("teammate"), bool):
            continue
        try:
            px, py = metric_location(player.get("location"))
        except (TypeError, ValueError, OverflowError):
            continue
        valid_players += 1
        if player["teammate"]:
            continue
        position = player.get("position") or {}
        if position.get("id") == 1 or position.get("name") == "Goalkeeper":
            keepers.append((px, py))
        elif position.get("id") is not None or position.get("name"):
            defenders.append((px, py))
    if not valid_players:
        return result
    # Count only observed, identified outfield opponents; never infer unseen players.
    if defenders or keepers:
        result["defenders_in_cone"] = sum(in_shooting_cone(x, y, px, py)
                                           for px, py in defenders)
    if defenders:
        result["nearest_defender_m"] = min(math.hypot(px - x, py - y)
                                            for px, py in defenders)
    if len(keepers) == 1:
        kx, ky = keepers[0]
        result["keeper_distance_m"] = math.hypot(kx - x, ky - y)
        result["keeper_depth_m"] = PITCH_LENGTH - kx
        result["keeper_lateral_offset_m"] = abs(ky - GOAL_Y)
    return result


def binary_flag(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if str(value).strip().lower() in {"true", "1", "1.0"}:
        return 1
    if str(value).strip().lower() in {"false", "0", "0.0"}:
        return 0
    raise ValueError(f"Unexpected binary flag: {value!r}")


def build_features(shots):
    if shots.empty or shots["shot_id"].duplicated().any():
        raise ValueError("Expected nonempty data with unique shot IDs.")
    rows = []
    for shot in shots.itertuples(index=False):
        x, y = metric_location((shot.shot_x, shot.shot_y))
        row = {column: getattr(shot, column) for column in METADATA}
        row.update(shot_geometry(x, y))
        row.update({column: getattr(shot, column) for column in CATEGORICAL_FEATURES})
        row.update({column: binary_flag(getattr(shot, column))
                    for column in ("first_time", "under_pressure", "is_penalty")})
        row.update(frame_features(x, y, shot.freeze_frame))
        rows.append(row)
    return pd.DataFrame(rows, columns=METADATA + FEATURE_SETS["full"])


def model_inputs(features, feature_set):
    """Select only approved shot-time features; labels and provider xG stay out."""
    return features.loc[:, list(FEATURE_SETS[feature_set])].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, default=Path("data/processed/shots.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--audit", type=Path, default=Path("results/data_audit/feature_missingness.csv"))
    args = parser.parse_args()
    features = build_features(pd.read_csv(args.shots, keep_default_na=False, na_values=[""]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Fixed precision keeps the file byte-identical across platforms, where
    # math library results can differ in the last binary digit.
    features.to_csv(args.output, index=False, lineterminator="\n", float_format=FLOAT_FORMAT)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    missing = model_inputs(features, "full").isna().sum().rename("missing_count").to_frame()
    missing["missing_fraction"] = missing["missing_count"] / len(features)
    missing.to_csv(args.audit, index_label="feature", lineterminator="\n")
    print(f"Wrote {len(features)} shots to {args.output}")


if __name__ == "__main__":
    main()
