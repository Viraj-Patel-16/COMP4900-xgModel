import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_SETS, THREE_SIXTY_FEATURES
from src.three_sixty import (cone_visible_fraction, inside_polygon, match_features, polygon_area,
                             polygon_points, subset, to_metres)
from src.train import make_pipeline


def square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_polygon_geometry():
    assert polygon_area(square(0, 0, 10, 5)) == pytest.approx(50)
    assert inside_polygon(5, 2, square(0, 0, 10, 5))
    assert not inside_polygon(11, 2, square(0, 0, 10, 5))
    # StatsBomb's flat list is scaled to the 105 x 68 m pitch.
    points = polygon_points([0, 0, 120, 0, 120, 80, 0, 80])
    assert polygon_area(points) == pytest.approx(105 * 68)
    assert polygon_points([1, 2, 3]) is None
    assert to_metres([130, -5]) == pytest.approx((113.75, -4.25))


def test_cone_visible_fraction():
    whole_pitch = square(0, 0, 105, 68)
    assert cone_visible_fraction(90, 34, whole_pitch) == 1
    assert cone_visible_fraction(90, 34, square(0, 0, 50, 68)) == 0
    half = cone_visible_fraction(90, 34, square(97.5, 0, 105, 68))
    assert 0 < half < 1


def event(uid, kind, location, **extra):
    return {"id": uid, "type": {"name": kind}, "period": 1, "location": location, **extra}


def player(x, y, teammate=False, keeper=False):
    return {"teammate": teammate, "actor": False, "keeper": keeper, "location": [x, y]}


def test_match_features_join_shot_and_key_pass():
    events = [
        event("p1", "Pass", [80, 40]),
        event("s1", "Shot", [108, 40], shot={"key_pass_id": "p1"}),
        event("s2", "Shot", [100, 40], shot={}),  # no 360 frame for this shot
        event("s3", "Shot", [100, 40], period=5, shot={}),  # shootout, skipped
    ]
    frames = [
        {"event_uuid": "s1", "visible_area": [80, 0, 120, 0, 120, 80, 80, 80],
         "freeze_frame": [player(110, 40), player(109, 41), player(100, 40),
                          player(119, 40, keeper=True), player(112, 40, teammate=True)]},
        {"event_uuid": "p1", "visible_area": [60, 0, 120, 0, 120, 80, 60, 80],
         "freeze_frame": [player(90, 40), player(70, 40), player(119, 40, keeper=True)]},
    ]
    rows = pd.DataFrame(match_features(events, frames)).set_index("shot_id")
    assert list(rows.index) == ["s1", "s2"]
    s1 = rows.loc["s1"]
    assert s1.has_shot_frame
    assert s1.goal_side_opponents_360 == 2  # keeper and teammate excluded
    assert s1.pressure_opponents_360 == 2  # within 3 m of the shooter
    assert s1.cone_opponents_360 == 1
    assert s1.cone_visible_fraction == 1
    assert s1.visible_area_m2 == pytest.approx(105 * 68 / 3)
    assert s1.keypass_goal_side_opponents_360 == 1
    s2 = rows.loc["s2"]
    assert not s2.has_shot_frame
    assert np.isnan(s2[list(THREE_SIXTY_FEATURES)].astype(float)).all()


def test_subset_keeps_framed_non_penalty_shots():
    assigned = pd.DataFrame({"shot_id": ["a", "b", "c", "d"], "is_penalty": [0, 0, 1, 0],
                             "partition": "train"})
    extra = pd.DataFrame({"shot_id": ["a", "b", "c"], "has_shot_frame": [True, False, True],
                          **{name: 1.0 for name in THREE_SIXTY_FEATURES}})
    assert subset(assigned, extra).shot_id.tolist() == ["a"]


@pytest.mark.parametrize("algorithm", ["logistic", "boosting"])
def test_full360_pipeline_handles_missing_context(algorithm):
    rng = np.random.default_rng(0)
    n = 200
    frame = pd.DataFrame({column: rng.uniform(0, 1, n) for column in FEATURE_SETS["full360"]})
    for column in ("body_part", "technique", "shot_type"):
        frame[column] = rng.choice(["A", "B"], n)
    frame.loc[::3, "keypass_goal_side_opponents_360"] = np.nan
    goal = (rng.random(n) < .3).astype(int)
    pipeline, _ = make_pipeline(algorithm, "full360")
    pipeline.fit(frame[list(FEATURE_SETS["full360"])], goal)
    p = pipeline.predict_proba(frame[list(FEATURE_SETS["full360"])])[:, 1]
    assert np.isfinite(p).all()


def test_unreadable_360_file_is_listed(tmp_path):
    import json
    from src.three_sixty import build_features
    data = tmp_path / "data"
    (data / "events").mkdir(parents=True)
    (data / "three-sixty").mkdir()
    shot = event("s1", "Shot", [100, 40], shot={})
    for match in ("1", "2"):
        (data / "events" / f"{match}.json").write_text(json.dumps([dict(shot, id=f"s{match}")]))
    (data / "three-sixty" / "1.json").write_text("[]")
    (data / "three-sixty" / "2.json").write_text("[ {")
    table, matches, unreadable = build_features(tmp_path)
    assert matches == 1 and unreadable == ["2.json"]
    assert table.shot_id.tolist() == ["s1"]
