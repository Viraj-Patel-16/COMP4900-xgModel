import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.calibration import calibrate_models
from src.evaluate import evaluate, reliability_bins, score_predictions
from src.features import model_inputs
from src.train import CONFIGURATIONS, make_pipeline


def test_reliability_bins():
    bins = reliability_bins([0, 1, 1], [0, .5, 1])
    assert bins.shots.sum() == 3
    assert bins.goals.sum() == 2
    assert bins.iloc[-1].shots == 1
    assert bins.iloc[1].shots == 0
    assert np.isnan(bins.iloc[1].observed_rate)
    with pytest.raises(ValueError):
        reliability_bins([1], [1.1])


def test_shared_provider_subset():
    predictions = pd.DataFrame(dict(goal=[0, 1, 1], variant=[.2, .8, .9],
                                    statsbomb_xg=[.1, .7, np.nan], competition_id=[1, 1, 2],
                                    match_id=[1, 1, 2], shot_type=["Open Play"] * 3))
    scores = score_predictions(predictions, ["variant"])
    overall = scores.loc[scores.group_type.eq("overall")]
    assert overall.loc[overall.scope.eq("all"), "shots"].tolist() == [3]
    assert overall.loc[overall.scope.eq("provider_overlap"), "shots"].tolist() == [2, 2]


def test_evaluation_pipeline(tmp_path):
    assigned = pd.DataFrame([
        dict(partition=part, is_penalty=0, goal=i % 2, shot_id=f"{part}-{i}",
             match_id=100 * j + i // 2, competition_id=j, season_id=1,
             statsbomb_xg=.2 if i else np.nan, distance_m=10 + i, angle_rad=.5,
             body_part="Foot", technique="Normal", shot_type="Open Play", first_time=0,
             under_pressure=0, keeper_distance_m=4., keeper_depth_m=2.,
             keeper_lateral_offset_m=1., defenders_in_cone=1, nearest_defender_m=3.)
        for j, part in enumerate(("train", "validation", "calibration", "test")) for i in range(12)
    ])
    train = assigned.loc[assigned.partition.eq("train")]
    base = tmp_path / "base"
    base.mkdir()
    provenance = {"features_sha256": "example", "manifest_sha256": "example"}
    for name, (algorithm, feature_set) in CONFIGURATIONS.items():
        pipeline, _ = make_pipeline(algorithm, feature_set)
        pipeline.fit(model_inputs(train, feature_set), train.goal)
        joblib.dump(dict(model=pipeline, feature_set=feature_set, provenance=provenance), base / f"{name}.joblib")
    (base / "training_metadata.json").write_text(json.dumps(dict(provenance=provenance, penalty_baseline=dict(probability=.75))))
    calibrated = tmp_path / "calibrated"
    calibrate_models(assigned, base, calibrated, tmp_path / "validation", provenance)
    output = tmp_path / "evaluation"
    scores = evaluate(assigned, calibrated, base, output, provenance)
    assert len(pd.read_csv(output / "test_predictions.csv")) == 12
    overall = scores.loc[scores.group_type.eq("overall")]
    assert len(overall) == 31
    assert (output / "reliability_provider.png").exists()
    assert json.loads((output / "evaluation_summary.json").read_text())["test_shots"] == 12
    with (calibrated / "logistic_geometry.joblib").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="artifact mismatch"):
        evaluate(assigned, calibrated, base, output, provenance)
