"""Extract shot events from a pinned StatsBomb Open Data checkout."""

import argparse
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_URL = "https://github.com/hudl/open-data.git"
DATA_REVISION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
DEFAULT_SOURCE = Path("data/raw/open-data")
OUTCOMES = {"goal", "blocked", "off t", "post", "saved", "saved off t",
            "saved to post", "wayward", "saved off target"}


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def verify_source(source):
    revision = git("-C", source, "rev-parse", "HEAD")
    if revision != DATA_REVISION:
        raise ValueError(f"Expected dataset {DATA_REVISION}, found {revision}")
    if git("-C", source, "status", "--porcelain", "--", "data"):
        raise ValueError("Dataset checkout contains local changes.")


def download(source):
    if not source.exists():
        source.mkdir(parents=True)
        git("init", source)
        git("-C", source, "remote", "add", "origin", DATA_URL)
        git("-C", source, "fetch", "--depth=1", "--filter=blob:none",
            "origin", DATA_REVISION)
        git("-C", source, "sparse-checkout", "set", "--no-cone",
            "/data/competitions.json", "/data/matches/", "/data/events/")
        git("-C", source, "checkout", "--detach", DATA_REVISION)
    verify_source(source)


def read_json(path):
    with path.open(encoding="utf-8", newline="\n") as handle:
        return json.load(handle)


def name(value):
    return value.get("name") if isinstance(value, dict) else None


def valid_location(value):
    return (isinstance(value, list) and len(value) >= 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in value[:2])
            and 0 <= value[0] <= 120 and 0 <= value[1] <= 80)


def probability(value):
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1):
        return float(value)
    return None


def extract_shot(event, match, competition, excluded):
    if name(event.get("type")) != "Shot":
        return None
    if event.get("period") == 5:
        excluded["penalty_shootout"] += 1
        return None
    shot = event.get("shot") or {}
    outcome = name(shot.get("outcome"))
    if not outcome or outcome.lower() not in OUTCOMES:
        excluded["unknown_outcome"] += 1
        return None
    location = event.get("location")
    if not valid_location(location):
        excluded["invalid_location"] += 1
        return None
    frame = shot.get("freeze_frame")
    has_frame = isinstance(frame, list) and len(frame) > 0
    shot_type = name(shot.get("type"))
    return {
        "shot_id": event["id"],
        "match_id": match["match_id"],
        "competition_id": competition["competition_id"],
        "competition_name": competition["competition_name"],
        "season_id": competition["season_id"],
        "season_name": competition["season_name"],
        "competition_gender": competition.get("competition_gender"),
        "period": event.get("period"),
        "minute": event.get("minute"),
        "second": event.get("second"),
        "shot_x": location[0],
        "shot_y": location[1],
        "body_part": name(shot.get("body_part")),
        "technique": name(shot.get("technique")),
        "shot_type": shot_type,
        "play_pattern": name(event.get("play_pattern")),
        "first_time": shot.get("first_time", False),
        "under_pressure": event.get("under_pressure", False),
        "is_penalty": shot_type == "Penalty",
        "has_freeze_frame": has_frame,
        "freeze_frame": json.dumps(frame, separators=(",", ":")) if has_frame else None,
        "has_360_match": match.get("match_status_360") == "available",
        "outcome": outcome,
        "goal": int(outcome.lower() == "goal"),
        "statsbomb_xg": probability(shot.get("statsbomb_xg")),
    }


def load_shots(source):
    data = source / "data"
    competitions = read_json(data / "competitions.json")
    rows, coverage, missing = [], [], []
    excluded = Counter()
    seen_matches = set()
    raw_shots = 0
    for competition in sorted(competitions, key=lambda c: (c["competition_id"], c["season_id"])):
        cid, sid = competition["competition_id"], competition["season_id"]
        matches = read_json(data / "matches" / str(cid) / f"{sid}.json")
        for match in sorted(matches, key=lambda m: m["match_id"]):
            mid = match["match_id"]
            if mid in seen_matches:
                raise ValueError(f"Duplicate match ID: {mid}")
            seen_matches.add(mid)
            event_path = data / "events" / f"{mid}.json"
            if not event_path.is_file():
                missing.append(mid)
                continue
            coverage.append({"competition_id": cid, "season_id": sid, "match_id": mid})
            for event in read_json(event_path):
                if name(event.get("type")) == "Shot":
                    raw_shots += 1
                    row = extract_shot(event, match, competition, excluded)
                    if row is not None:
                        rows.append(row)
    shots = pd.DataFrame(rows)
    if shots.empty:
        raise ValueError("No eligible shots found.")
    if shots["shot_id"].duplicated().any():
        raise ValueError("Duplicate shot IDs found.")
    if raw_shots != len(shots) + sum(excluded.values()):
        raise ValueError("Shot accounting does not balance.")
    metadata = {
        "dataset_revision": DATA_REVISION,
        "competition_seasons": len(competitions),
        "competitions": len({c["competition_id"] for c in competitions}),
        "listed_matches": len(seen_matches),
        "loaded_matches": len(coverage),
        "missing_event_match_ids": missing,
        "raw_shots": raw_shots,
        "excluded_shots": dict(excluded),
    }
    return shots, pd.DataFrame(coverage), metadata


def write_audit(shots, matches, metadata, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        **metadata,
        "eligible_shots": len(shots),
        "goals": int(shots["goal"].sum()),
        "goal_rate": float(shots["goal"].mean()),
        "penalties": int(shots["is_penalty"].sum()),
        "shots_with_freeze_frame": int(shots["has_freeze_frame"].sum()),
        "shots_with_provider_xg": int(shots["statsbomb_xg"].notna().sum()),
        "shots_in_360_available_matches": int(shots["has_360_match"].sum()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    groups = ["competition_id", "season_id"]
    per_season = shots.groupby(groups).agg(
        competition_name=("competition_name", "first"),
        season_name=("season_name", "first"),
        shots=("shot_id", "size"),
        goals=("goal", "sum"),
        goal_rate=("goal", "mean"),
        penalties=("is_penalty", "sum"),
        freeze_frames=("has_freeze_frame", "sum"),
        provider_xg=("statsbomb_xg", "count"),
    ).join(matches.groupby(groups).size().rename("loaded_matches"), how="outer")
    per_season.to_csv(output / "competition_seasons.csv", lineterminator="\n")
    shots.groupby("competition_id").agg(
        competition_name=("competition_name", "first"),
        matches_with_shots=("match_id", "nunique"),
        shots=("shot_id", "size"),
        goals=("goal", "sum"),
        goal_rate=("goal", "mean"),
        freeze_frames=("has_freeze_frame", "sum"),
    ).to_csv(output / "competitions.csv", lineterminator="\n")
    shots.groupby("shot_type", dropna=False).agg(
        shots=("shot_id", "size"), goals=("goal", "sum"),
        goal_rate=("goal", "mean"),
    ).to_csv(output / "shot_types.csv", lineterminator="\n")
    shots["outcome"].value_counts().rename("shots").to_csv(output / "outcomes.csv", lineterminator="\n")
    missing = shots.isna().sum().rename("missing_count").to_frame()
    missing["missing_fraction"] = missing["missing_count"] / len(shots)
    missing.to_csv(output / "missing_values.csv", index_label="field", lineterminator="\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--shots", type=Path, default=Path("data/processed/shots.csv"))
    parser.add_argument("--audit", type=Path, default=Path("results/data_audit"))
    args = parser.parse_args()
    if args.download:
        download(args.source)
    else:
        verify_source(args.source)
    shots, matches, metadata = load_shots(args.source)
    args.shots.parent.mkdir(parents=True, exist_ok=True)
    shots.to_csv(args.shots, index=False, lineterminator="\n")
    summary = write_audit(shots, matches, metadata, args.audit)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
