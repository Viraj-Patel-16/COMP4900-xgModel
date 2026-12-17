import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.calibration import (METHODS, calibrate_models, calibrated_probabilities,
                             fit_calibrators, probability_scores)
from src.features import model_inputs
from src.train import CONFIGURATIONS, make_pipeline


def test_calibrators():
    p = np.array([0., .1, .2, .4, .6, .8, .9, 1.])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    fitted = fit_calibrators(p, y)
    for method in METHODS:
        q = calibrated_probabilities(p, fitted, method)
        assert np.isfinite(q).all() and ((0 <= q) & (q <= 1)).all()
        assert np.isfinite(probability_scores(y, q)["log_loss"])
    assert np.array_equal(calibrated_probabilities(p, fitted, "raw"), p)
    assert (np.diff(calibrated_probabilities(p, fitted, "isotonic")) >= 0).all()
    with pytest.raises(ValueError):
        fit_calibrators(p, np.zeros(len(p)))


def test_calibration_pipeline(tmp_path):
    rows = pd.DataFrame([
        dict(partition=part, is_penalty=0, goal=i % 2, distance_m=10 + i,
             angle_rad=.5, body_part="Foot", technique="Normal", shot_type="Open Play",
             first_time=0, under_pressure=0, keeper_distance_m=4., keeper_depth_m=2.,
             keeper_lateral_offset_m=1., defenders_in_cone=1, nearest_defender_m=3.)
        for part in ("train", "validation", "calibration", "test") for i in range(12)
    ])
    train = rows.loc[rows.partition.eq("train")]
    models = tmp_path / "base"
    models.mkdir()
    provenance = {"features_sha256": "example", "manifest_sha256": "example"}
    for name, (algorithm, feature_set) in CONFIGURATIONS.items():
        pipeline, _ = make_pipeline(algorithm, feature_set)
        pipeline.fit(model_inputs(train, feature_set), train.goal)
        joblib.dump(dict(model=pipeline, feature_set=feature_set, provenance=provenance),
                    models / f"{name}.joblib")
    output = tmp_path / "calibrated"
    scores = calibrate_models(rows, models, output, tmp_path / "results", provenance)
    assert len(scores) == 15 and scores.shots.eq(12).all()
    selection = json.loads((output / "selection.json").read_text())
    assert len(selection["best_per_model"]) == 5
    assert selection["best_overall"] == scores.iloc[0][["model", "method"]].to_dict()
    # Changing test labels must not change validation scores or selected methods.
    rows.loc[rows.partition.eq("test"), "goal"] = 0
    repeated = calibrate_models(rows, models, output, tmp_path / "results", provenance)
    pd.testing.assert_frame_equal(scores, repeated)
    with pytest.raises(ValueError, match="artifact mismatch"):
        calibrate_models(rows, models, output, tmp_path / "results", {})
