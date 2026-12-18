import json

import pandas as pd
import pytest

from src.split import assign_partitions, file_hash, load_split, make_split, summarize


@pytest.fixture
def shots():
    return pd.DataFrame([
        {"shot_id": f"{cid}-{mid}-{goal}", "match_id": cid * 100 + mid,
         "competition_id": cid, "goal": goal, "is_penalty": 0}
        for cid in range(1, 5) for mid in range(20) for goal in (0, 1)
    ])


def test_split_is_deterministic_and_grouped(shots):
    manifest = make_split(shots, [3, 4])
    assert manifest == make_split(shots.sample(frac=1, random_state=7), [4, 3])
    assigned = assign_partitions(shots, manifest)
    assert assigned.groupby("match_id")["partition"].nunique().eq(1).all()
    assert set(assigned.loc[assigned.partition.eq("test"), "competition_id"]) == {3, 4}
    assert set(assigned.loc[~assigned.partition.eq("test"), "competition_id"]) == {1, 2}
    assert sorted(len(ids) for key, ids in manifest["matches"].items() if key != "test") == [6, 6, 28]
    assert summarize(assigned)["shots"].sum() == len(shots)


@pytest.mark.parametrize("ids", [[3], [3, 9], [1, 2, 3, 4]])
def test_invalid_competitions(shots, ids):
    with pytest.raises(ValueError):
        make_split(shots, ids)


def test_overlap_rejected(shots):
    manifest = make_split(shots, [3, 4])
    manifest["matches"]["train"].append(manifest["matches"]["test"][0])
    with pytest.raises(ValueError, match="overlaps"):
        assign_partitions(shots, manifest)


def test_wrong_competition_rejected(shots):
    manifest = make_split(shots, [3, 4])
    manifest["matches"]["train"][0], manifest["matches"]["test"][0] = (
        manifest["matches"]["test"][0], manifest["matches"]["train"][0])
    with pytest.raises(ValueError, match="Competition leakage"):
        assign_partitions(shots, manifest)


def test_class_support_required(shots):
    shots.loc[shots.competition_id.isin([3, 4]), "goal"] = 0
    with pytest.raises(ValueError, match="goals and misses"):
        make_split(shots, [3, 4])


def test_frozen_input(shots, tmp_path):
    path = tmp_path / "features.csv"
    shots.to_csv(path, index=False)
    manifest = make_split(shots, [3, 4])
    manifest["features_sha256"] = file_hash(path)
    config = tmp_path / "manifest.json"
    config.write_text(json.dumps(manifest), encoding="utf-8")
    assert len(load_split(path, config)) == len(shots)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="differs"):
        load_split(path, config)


def test_text_hash_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{\n  "a": 1\n}\n')
    crlf.write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
    assert file_hash(lf) == file_hash(crlf)
    # Binary artifacts keep exact byte hashing.
    a, b = tmp_path / "a.joblib", tmp_path / "b.joblib"
    a.write_bytes(b"x\ny")
    b.write_bytes(b"x\r\ny")
    assert file_hash(a) != file_hash(b)
