import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_SETS, model_inputs
from src.train import CONFIGURATIONS, fit_models, grouped_folds, make_pipeline, training_rows


@pytest.fixture
def assigned():
    rows = []
    for partition, offset in [("train", 0), ("validation", 100), ("calibration", 200), ("test", 300)]:
        for match in range(10):
            for goal in (0, 1):
                rows.append(dict(partition=partition, match_id=offset + match, goal=goal,
                                 is_penalty=0, distance_m=25 - goal * 10 + match / 10,
                                 angle_rad=0.2 + goal * 0.3, body_part="Foot",
                                 technique="Normal", shot_type="Open Play", first_time=0,
                                 under_pressure=1 - goal, keeper_distance_m=np.nan,
                                 keeper_depth_m=2.0, keeper_lateral_offset_m=0.5,
                                 defenders_in_cone=1 - goal, nearest_defender_m=2.0,
                                 statsbomb_xg=goal))
    rows.append(dict(rows[0], is_penalty=1, goal=1))
    return pd.DataFrame(rows)


def test_training_subset_and_folds(assigned):
    train = training_rows(assigned)
    assert len(train) == 20
    assert set(train.partition) == {"train"}
    assert train.is_penalty.eq(0).all()
    for fit, score in grouped_folds(train):
        assert set(train.iloc[fit].match_id).isdisjoint(train.iloc[score].match_id)
    with pytest.raises(ValueError):
        grouped_folds(train, 11)


@pytest.mark.parametrize("name", list(CONFIGURATIONS))
def test_pipeline_handles_missing_and_unseen_values(assigned, name):
    algorithm, feature_set = CONFIGURATIONS[name]
    train = training_rows(assigned)
    pipeline, _ = make_pipeline(algorithm, feature_set)
    inputs = model_inputs(train, feature_set)
    pipeline.fit(inputs, train.goal)
    unseen = train.iloc[:2].copy()
    unseen["body_part"] = "Head"
    unseen["keeper_depth_m"] = np.nan
    probabilities = pipeline.predict_proba(model_inputs(unseen, feature_set))
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert tuple(pipeline.feature_names_in_) == FEATURE_SETS[feature_set]


def test_fit_and_save(assigned, tmp_path, monkeypatch):
    # Reduce the grids for a fast end-to-end test.
    from src import train as module
    original = module.make_pipeline

    def small_grid(algorithm, feature_set):
        pipeline, grid = original(algorithm, feature_set)
        return pipeline, {key: values[:1] for key, values in grid.items()}

    monkeypatch.setattr(module, "make_pipeline", small_grid)
    summary = fit_models(assigned, tmp_path / "models", tmp_path / "results", n_splits=2)
    assert set(summary.model) == set(CONFIGURATIONS)
    assert summary.training_shots.eq(20).all()
    for name, (_, feature_set) in CONFIGURATIONS.items():
        saved = joblib.load(tmp_path / "models" / f"{name}.joblib")
        assert saved["feature_set"] == feature_set
        assert saved["model"].predict_proba(model_inputs(assigned.iloc[:1], feature_set)).shape == (1, 2)
        assert (tmp_path / "results" / f"{name}_cv.csv").exists()
    assert (tmp_path / "models" / "training_metadata.json").exists()


def test_logistic_uses_splines_for_continuous_inputs(assigned):
    train = training_rows(assigned)
    pipeline, _ = make_pipeline("logistic", "full")
    pipeline.fit(model_inputs(train, "full"), train.goal)
    transformers = pipeline.named_steps["preprocess"].named_transformers_
    assert set(transformers) >= {"spline", "linear", "missing", "categorical"}
    spline_columns = dict((name, cols) for name, _, cols in pipeline.named_steps["preprocess"].transformers_)
    assert "distance_m" in spline_columns["spline"]
    assert "first_time" in spline_columns["linear"]


def test_spline_logistic_fits_nonmonotone_effect():
    # Goal probability peaks at mid-range distance: a linear term cannot represent this.
    rng = np.random.default_rng(0)
    distance = rng.uniform(0, 30, 4000)
    goal = rng.random(4000) < np.where(abs(distance - 15) < 5, .6, .05)
    frame = pd.DataFrame({"distance_m": distance, "angle_rad": .5})
    pipeline, _ = make_pipeline("logistic", "geometry")
    pipeline.fit(frame, goal.astype(int))
    p = pipeline.predict_proba(pd.DataFrame({"distance_m": [2., 15., 28.], "angle_rad": .5}))[:, 1]
    assert p[1] > p[0] + .3 and p[1] > p[2] + .3
