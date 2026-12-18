import pytest

from src.tune import candidate_grid, improves


def test_logistic_grid_keeps_original_winner():
    grid = candidate_grid("logistic_full", {"model__C": 10.0})
    assert grid[0] == {"model__C": [10.0]}
    assert [g["model__C"][0] for g in grid] == [10.0, 0.003, 0.03, 0.3, 3.0, 30.0, 100.0]


def test_boosting_grid_keeps_original_winner():
    initial = {"model__learning_rate": .05, "model__max_iter": 200,
               "model__max_leaf_nodes": 15}
    grid = candidate_grid("boosting_full", initial)
    assert grid[0] == {key: [value] for key, value in {**initial, "model__l2_regularization": 0.0}.items()}
    assert len(grid) == 14
    assert len({tuple(sorted((k, v[0]) for k, v in g.items())) for g in grid}) == 14
    assert max(g["model__max_iter"][0] for g in grid) == 500


def test_duplicate_incumbent_removed():
    grid = candidate_grid("logistic_full", {"model__C": 30.0})
    assert len(grid) == 6


def test_selection_and_invalid_model():
    assert improves(.26, .27)
    assert not improves(.27, .27)
    assert not improves(.28, .27)
    with pytest.raises(ValueError):
        candidate_grid("unknown_model", {})


@pytest.mark.parametrize("name", ["logistic_geometry", "logistic_event", "logistic_full"])
def test_all_logistic_models_share_follow_up_grid(name):
    grid = candidate_grid(name, {"model__C": 1.0})
    assert [g["model__C"][0] for g in grid] == [1.0, 0.003, 0.03, 0.3, 3.0, 30.0, 100.0]


@pytest.mark.parametrize("name", ["boosting_event", "boosting_full"])
def test_all_boosting_models_share_follow_up_grid(name):
    initial = {"model__learning_rate": .1, "model__max_iter": 100, "model__max_leaf_nodes": 31}
    assert len(candidate_grid(name, initial)) == 14
