"""Freeze competition-level test and match-level development partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PARTITIONS = ("train", "validation", "calibration", "test")


TEXT_SUFFIXES = {".csv", ".json"}


def file_hash(path):
    """SHA-256 of a file; text files are hashed with LF line endings.

    Normalizing CRLF to LF keeps provenance checks identical across Windows,
    macOS and Linux checkouts. Binary artifacts are hashed byte for byte.
    """
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_rows(shots):
    required = ["shot_id", "match_id", "competition_id", "goal", "is_penalty"]
    if shots.empty or shots[required].isna().any().any():
        raise ValueError("Expected nonempty shots with complete split metadata.")
    if shots["shot_id"].duplicated().any():
        raise ValueError("Duplicate shot IDs.")
    if not shots["goal"].isin([0, 1]).all() or not shots["is_penalty"].isin([0, 1]).all():
        raise ValueError("Expected binary goal and penalty flags.")
    if shots.groupby("match_id")["competition_id"].nunique().gt(1).any():
        raise ValueError("A match belongs to multiple competitions.")


def make_split(shots, test_competitions, seed=SEED):
    validate_rows(shots)
    held_out = sorted(set(test_competitions))
    available = set(shots["competition_id"])
    if len(held_out) < 2 or not set(held_out) < available:
        raise ValueError("Specify at least two existing test competitions and leave development data.")
    test_mask = shots["competition_id"].isin(held_out)
    test = sorted(map(int, shots.loc[test_mask, "match_id"].unique()))
    development = sorted(map(int, shots.loc[~test_mask, "match_id"].unique()))
    train, reserved = train_test_split(development, test_size=0.30, random_state=seed)
    validation, calibration = train_test_split(reserved, test_size=0.50, random_state=seed)
    groups = {key: sorted(ids) for key, ids in zip(PARTITIONS, (train, validation, calibration, test))}
    manifest = {"seed": seed, "test_competitions": held_out, "matches": groups}
    assign_partitions(shots, manifest)
    return manifest


def assign_partitions(shots, manifest):
    validate_rows(shots)
    groups = manifest["matches"]
    if set(groups) != set(PARTITIONS) or any(not groups[key] for key in PARTITIONS):
        raise ValueError("Invalid or empty partition.")
    pairs = [(mid, key) for key, ids in groups.items() for mid in ids]
    mapping = dict(pairs)
    if len(mapping) != len(pairs) or set(mapping) != set(shots["match_id"]):
        raise ValueError("Partition manifest overlaps or does not cover the input matches.")
    assigned = shots.assign(partition=shots["match_id"].map(mapping))
    expected_test = assigned["competition_id"].isin(manifest["test_competitions"])
    if not expected_test.eq(assigned["partition"].eq("test")).all():
        raise ValueError("Competition leakage in the test partition.")
    # The primary analysis excludes in-match penalties; both outcomes must remain present.
    for key in PARTITIONS:
        subset = assigned.loc[assigned["partition"].eq(key) & assigned["is_penalty"].eq(0)]
        if subset["goal"].nunique() != 2:
            raise ValueError(f"Partition {key} needs goals and misses among non-penalty shots.")
    return assigned


def summarize(assigned):
    rows = []
    for (partition, competition), group in assigned.groupby(["partition", "competition_id"]):
        non_penalty = group.loc[group["is_penalty"].eq(0)]
        rows.append({"partition": partition, "competition_id": int(competition),
                     "matches": group["match_id"].nunique(), "shots": len(group),
                     "goals": int(group["goal"].sum()), "goal_rate": group["goal"].mean(),
                     "penalties": int(group["is_penalty"].sum()),
                     "non_penalty_goals": int(non_penalty["goal"].sum())})
    return pd.DataFrame(rows)


def load_split(features_path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["features_sha256"] != file_hash(features_path):
        raise ValueError("Feature file differs from the frozen split input.")
    return assign_partitions(pd.read_csv(features_path), manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--test-competitions", nargs="+", type=int, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/data_audit/split_summary.csv"))
    args = parser.parse_args()
    shots = pd.read_csv(args.features)
    manifest = make_split(shots, args.test_competitions)
    manifest["features_sha256"] = file_hash(args.features)
    if args.manifest.exists():
        old = json.loads(args.manifest.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Existing split differs; refusing to overwrite the frozen manifest.")
    else:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary = summarize(assign_partitions(shots, manifest))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, lineterminator="\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
