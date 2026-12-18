import json
from collections import Counter

import pandas as pd
import pytest

from src.data_loader import extract_shot, load_shots, write_audit


def shot_event(**updates):
    event = {
        "id": "shot-1", "type": {"name": "Shot"}, "period": 1,
        "location": [110, 40],
        "shot": {"outcome": {"name": "Goal"}, "type": {"name": "Open Play"},
                 "statsbomb_xg": 0.3, "end_location": [120, 40],
                 "freeze_frame": [{"location": [119, 40], "teammate": False}]},
    }
    event.update(updates)
    return event


COMPETITION = {"competition_id": 1, "competition_name": "Example",
               "season_id": 2, "season_name": "2024"}
MATCH = {"match_id": 10, "match_status_360": "available"}


def test_extract_shot():
    row = extract_shot(shot_event(), MATCH, COMPETITION, Counter())
    assert row["goal"] == 1
    assert row["statsbomb_xg"] == 0.3
    assert row["has_freeze_frame"]
    assert row["has_360_match"]
    assert row["under_pressure"] is False
    assert row["first_time"] is False
    assert "end_location" not in row


@pytest.mark.parametrize("updates,reason", [
    ({"period": 5}, "penalty_shootout"),
    ({"location": [121, 40]}, "invalid_location"),
    ({"shot": {"outcome": {"name": "Unknown"}}}, "unknown_outcome"),
])
def test_exclusions(updates, reason):
    excluded = Counter()
    assert extract_shot(shot_event(**updates), MATCH, COMPETITION, excluded) is None
    assert excluded[reason] == 1


def test_penalty_missing_context():
    event = shot_event(shot={"outcome": {"name": "Saved"},
                             "type": {"name": "Penalty"}})
    row = extract_shot(event, MATCH, COMPETITION, Counter())
    assert row["goal"] == 0
    assert row["is_penalty"]
    assert row["statsbomb_xg"] is None
    assert row["freeze_frame"] is None
    assert not row["has_freeze_frame"]


def test_load_and_audit(tmp_path):
    data = tmp_path / "data"
    records = {
        "competitions.json": [COMPETITION],
        "matches/1/2.json": [MATCH, {"match_id": 11}],
        "events/10.json": [shot_event(), shot_event(id="shootout", period=5),
                           {"type": {"name": "Pass"}}],
    }
    for filename, value in records.items():
        path = data / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    shots, matches, metadata = load_shots(tmp_path)
    assert len(shots) == 1
    assert metadata["raw_shots"] == 2
    assert metadata["missing_event_match_ids"] == [11]
    assert metadata["excluded_shots"] == {"penalty_shootout": 1}
    output = tmp_path / "audit"
    summary = write_audit(shots, matches, metadata, output)
    assert summary["goals"] == 1
    assert summary["shots_with_freeze_frame"] == 1
    assert pd.read_csv(output / "competitions.csv").iloc[0]["shots"] == 1
