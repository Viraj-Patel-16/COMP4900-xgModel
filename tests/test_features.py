import json
import math

import numpy as np
import pandas as pd
import pytest

from src.features import (FEATURE_SETS, FRAME_FEATURES, THREE_SIXTY_FEATURES, binary_flag, build_features,
                          frame_features, in_shooting_cone, metric_location,
                          model_inputs, shot_geometry)


def test_metric_geometry():
    assert metric_location((120, 40)) == (105, 34)
    x, y = metric_location((108, 40))
    geometry = shot_geometry(x, y)
    assert geometry["distance_m"] == pytest.approx(10.5)
    assert geometry["angle_rad"] == pytest.approx(2 * math.atan(3.66 / 10.5))
    assert shot_geometry(x, y - 10) == shot_geometry(x, y + 10)
    assert shot_geometry(x, y - 10)["angle_rad"] < geometry["angle_rad"]
    with pytest.raises(ValueError):
        metric_location((121, 40))


def test_cone_boundaries():
    assert in_shooting_cone(90, 34, 100, 34)
    assert not in_shooting_cone(90, 34, 100, 45)
    assert not in_shooting_cone(90, 34, 89, 34)
    assert not in_shooting_cone(105, 34, 105, 34)


def test_frame_features():
    frame = [
        {"location": [119, 40], "teammate": False, "position": {"id": 1}},
        {"location": [114, 40], "teammate": False, "position": {"id": 3}},
        {"location": [114, 55], "teammate": False, "position": {"id": 4}},
        {"location": [109, 40], "teammate": True, "position": {"id": 17}},
    ]
    result = frame_features(*metric_location((108, 40)), json.dumps(frame))
    assert result["defenders_in_cone"] == 1
    assert result["nearest_defender_m"] == pytest.approx(5.25)
    assert result["keeper_distance_m"] == pytest.approx(9.625)
    assert result["keeper_depth_m"] == pytest.approx(0.875)
    assert result["keeper_lateral_offset_m"] == 0


@pytest.mark.parametrize("frame", [None, np.nan, "[]", "invalid", [{}]])
def test_missing_frame(frame):
    assert all(math.isnan(v) for v in frame_features(90, 34, frame).values())


def test_no_keeper():
    frame = [{"location": [114, 55], "teammate": False, "position": {"id": 4}}]
    result = frame_features(90, 34, frame)
    assert result["defenders_in_cone"] == 0
    assert math.isnan(result["keeper_distance_m"])


def test_feature_allowlists():
    shot = dict(shot_id="s1", match_id=1, competition_id=2, season_id=3,
                competition_name="Example", season_name="2024", is_penalty=False,
                goal=1, statsbomb_xg=0.25, shot_x=108, shot_y=40,
                body_part="Right Foot", technique="Normal", shot_type="Open Play",
                first_time="False", under_pressure="True", freeze_frame=None,
                outcome="Goal", end_location="ignored")
    features = build_features(pd.DataFrame([shot]))
    assert features.loc[0, "first_time"] == 0
    assert features.loc[0, "under_pressure"] == 1
    assert features.loc[0, "goal"] == 1
    assert features.loc[0, list(FRAME_FEATURES)].isna().all()
    # full360 needs the separate 360 table, so features.csv never carries it.
    assert not set(THREE_SIXTY_FEATURES).intersection(features.columns)
    for key, columns in FEATURE_SETS.items():
        if key == "full360":
            continue
        inputs = model_inputs(features, key)
        assert tuple(inputs.columns) == columns
        assert not {"goal", "statsbomb_xg", "outcome", "end_location", "match_id"}.intersection(inputs)
    assert math.isnan(binary_flag(np.nan))
    with pytest.raises(ValueError):
        binary_flag("unknown")
