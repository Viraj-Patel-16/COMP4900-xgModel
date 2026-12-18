import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import (VARIANTS, analyze, compare_variants, flag_sparse_bins,
                          high_confidence_errors, losses, paired_bootstrap)


@pytest.fixture
def predictions():
    rows = []
    for cid in (1, 2):
        for match in range(3):
            for i in range(match + 2):
                goal = i % 2
                row = dict(shot_id=f"{cid}-{match}-{i}", competition_id=cid,
                           match_id=cid * 10 + match, season_id=1, shot_type="Open Play",
                           goal=goal, statsbomb_xg=.2 if i else np.nan)
                row.update({name: .7 if goal else .3 for name in VARIANTS})
                rows.append(row)
    return pd.DataFrame(rows)


def test_losses():
    assert np.allclose(losses([0, 1], [.2, .8])[:, 1], [.04, .04])
    assert np.isfinite(losses([1, 0], [0, 1])).all()
    with pytest.raises(ValueError):
        losses([1], [1.1])


def test_paired_bootstrap(predictions):
    rows = predictions.assign(candidate=.5, reference=.5)
    result = paired_bootstrap(rows, "candidate", "reference", 50)
    assert all(r["difference"] == r["ci_lower"] == r["ci_upper"] == 0 for r in result)
    rows["candidate"] = np.where(rows.goal.eq(1), .8, .2)
    result = paired_bootstrap(rows, "candidate", "reference", 50)
    assert result == paired_bootstrap(rows, "candidate", "reference", 50)
    assert all(r["ci_upper"] < 0 and r["matches"] == 6 for r in result)
    expected = losses(rows.goal, rows.candidate) - losses(rows.goal, rows.reference)
    assert np.allclose([r["difference"] for r in result], expected.mean(axis=0))


def test_comparisons(predictions):
    result = compare_variants(predictions, "logistic_full_raw", 20)
    assert len(result) == 32
    provider = result.loc[result.comparison.eq("provider")]
    assert provider.shots.eq(predictions.statsbomb_xg.notna().sum()).all()
    assert result.loc[result.comparison.ne("provider"), "shots"].eq(len(predictions)).all()


def test_sparse_bins():
    bins = pd.DataFrame(dict(shots=[0, 20, 30], goals=[0, 4, 10],
                             mean_probability=[np.nan, .2, .4], observed_rate=[np.nan, .2, 1/3]))
    assert flag_sparse_bins(bins)["sparse"].tolist() == [True, True, False]


def test_high_confidence_errors(predictions):
    selected = "logistic_full_raw"
    predictions[selected] = np.where(predictions.goal.eq(1), .1, .9)
    errors = high_confidence_errors(predictions, selected)
    assert len(errors) == len(predictions)
    assert set(errors.error_type) == {"low_probability_goal", "high_probability_miss"}


def test_analysis_outputs(predictions, tmp_path):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    predictions.to_csv(evaluation / "test_predictions.csv", index=False)
    pd.DataFrame(dict(shots=[20], goals=[3], mean_probability=[.2], observed_rate=[.15])).to_csv(
        evaluation / "reliability_bins.csv", index=False)
    summary = dict(selected_variant="logistic_full_raw", test_shots=len(predictions),
                   test_goals=int(predictions.goal.sum()), test_matches=6,
                   test_competitions=[1, 2], provenance={})
    (evaluation / "evaluation_summary.json").write_text(json.dumps(summary))
    output = tmp_path / "analysis"
    assert len(analyze(evaluation, output, 20)) == 32
    assert len(list(output.iterdir())) == 5
    assert json.loads((output / "analysis_summary.json").read_text())["bootstrap_replicates"] == 20
    summary["test_shots"] = 0
    (evaluation / "evaluation_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="counts"):
        analyze(evaluation, output, 20)
