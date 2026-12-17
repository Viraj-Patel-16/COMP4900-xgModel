# Open, Calibrated xG Model

An expected goals (xG) model for soccer using StatsBomb open event data. This project corresponds to Stage 1 sub-project P2-a of the CARDS soccer analytics research program at Carleton University.

## Objectives

- Compare L2-regularized logistic regression and gradient boosting.
- Evaluate uncalibrated, Platt-calibrated and isotonic-calibrated probabilities.
- Test on held-out competitions using log-loss, Brier score and reliability diagrams.
- Compare predictions with StatsBomb xG on the same eligible shots.
- Measure the contribution of shot-level freeze-frame features.

Additional StatsBomb 360 context is an optional extension.

## Environment

Use Python 3.10 or 3.11 and Git. The initial corpus run uses Python 3.10.8. From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
```

## Project layout

- `src/`: data extraction, feature engineering, training and evaluation modules.
- `tests/`: automated tests added alongside implementation.
- `data/`: local source and processed data (not tracked).
- `models/`: generated model artifacts (not tracked during development).
- `results/`: generated experiment outputs.

Output directories will be created by the corresponding scripts.

## Data and evaluation

The data source is [StatsBomb Open Data](https://github.com/hudl/open-data). Use and attribution must follow its published terms. The source is pinned to commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The competition split is recorded in `splits/manifest.json` (commit `9819ad2`) before model training. Published research must credit StatsBomb and include its logo as requested in the upstream terms.

Shot outcomes and provider xG are excluded from model inputs. Model tuning and calibration use development data only; final evaluation uses separate held-out competitions. Provider xG is an external reference, not a training feature.

## Data acquisition and audit

From the repository root, with the environment activated:

```bash
python -m src.data_loader --download
python -m pytest -q
```

The first command fetches the pinned upstream revision into `data/raw/open-data`, extracts the eligible shots, and writes:

- `data/processed/shots.csv`: shot-level records, including labels and provider reference probabilities for evaluation only.
- `results/data_audit/summary.json`: corpus totals, exclusions, coverage, and source revision.
- `results/data_audit/competition_seasons.csv` and `competitions.csv`: match, shot, and goal counts by competition.
- `results/data_audit/shot_types.csv`, `outcomes.csv`, and `missing_values.csv`: distribution and missingness checks.

To repeat extraction without downloading again, run `python -m src.data_loader`. If a download is interrupted, remove the incomplete local checkout or repair it before retrying. Missing event files are explicitly listed in the audit.

Penalty shootouts are excluded; in-match penalties are retained and flagged for separate evaluation. Invalid locations and unknown outcomes are counted as exclusions. StatsBomb's 120-by-80 coordinates and shot-level freeze frames are retained for the next feature-engineering stage. The 360 indicator is match-level metadata, not evidence that a specific shot has a 360 snapshot. Optional true-only event flags default to false when absent.

The shot table contains target and evaluation columns; it is not a model input matrix. Training will use an explicit feature allowlist.

## Feature engineering

After extracting shots, run:

```bash
python -m src.features
python -m pytest -q
```

This produces `data/processed/features.csv` and `results/data_audit/feature_missingness.csv`. All feature calculations are deterministic and use only shot-time information. Coordinates are scaled from StatsBomb's normalized 120 x 80 pitch to an assumed 105 x 68 m pitch, with a centered 7.32 m goal. Distances are therefore standardized estimates, not measurements of each stadium.

| Feature set | Model inputs |
| --- | --- |
| Geometry | Distance to goal center (m), angle between goalposts (radians) |
| Event | Geometry, body part, technique, shot type, first-time shot, recorded pressure |
| Full | Event features, goalkeeper distance to shooter, goalkeeper depth from goal line, goalkeeper lateral offset from goal center, observed outfield opponents in the shooting cone, distance to nearest observed outfield opponent |

The shooting cone is the triangle joining the shot location to the goalposts. Only recorded opponents with known positions are counted; the goalkeeper is excluded from outfield defender features. Missing or invalid freeze-frame data and unobserved keeper locations remain missing rather than being treated as zeros. The count is not a claim about unseen defenders. Categorical encoding, scaling and imputation will be fitted exclusively on development training partitions.

The explicit feature allowlists in `src/features.py` exclude shot outcome, provider xG, match and competition identifiers, and other metadata from model input. Penalties remain identifiable for separate assessment.

## Data splitting

Inspect the complete competition audit before selecting at least two held-out competition IDs. Choose them using coverage and class support, not model performance. For the reported experiment, Ligue 1 (7) and FA Women's Super League (37) were chosen using sample coverage and class support before model training:

```bash
python -m src.split --test-competitions 7 37
python -m pytest -q
```

All seasons of the selected competitions are reserved for final testing. Remaining matches are randomly assigned to development training (70%), validation (15%) and calibration (15%), approximately by match count, using seed 42. Every shot from a match belongs to exactly one partition. Model fitting and preprocessing use training matches, hyperparameter tuning uses grouped folds within training, calibration is fitted on the calibration partition, and method selection uses validation. Test data is reserved for final evaluation after all choices are fixed.

The primary analysis uses non-penalty shots. In-match penalties remain assigned to their match's partition for a separate assessment. No stratification or repeated seed searching is performed; each partition must contain both outcomes among non-penalty shots.

The script writes `splits/manifest.json` (seed, held-out competition IDs, match IDs for every partition, and SHA-256 of the feature CSV) and `results/data_audit/split_summary.csv` (coverage and goal balance). Commit the manifest before training. Existing manifests cannot be silently overwritten, and the training/evaluation loaders must verify the feature file hash. The hash describes the exact CSV, including its formatting.

## Model training

After freezing and committing the actual split manifest, run:

```bash
python -m src.train
python -m pytest -q
```

Five uncalibrated configurations are fitted: logistic regression with geometry, event and full feature sets, and histogram-based gradient boosting with event and full feature sets. Each uses the same non-penalty training shots and five match-grouped cross-validation folds. Hyperparameters are selected by mean fold log-loss; mean fold Brier score is recorded as a secondary metric.

Logistic regression uses L2 regularization (C in 0.01, 0.1, 1, 10) and standardized numeric inputs. Gradient boosting searches learning rates 0.05 and 0.1, maximum leaf counts 15 and 31, and 100 and 200 iterations. Automatic early stopping is disabled so no ungrouped internal validation split is used. Both use median numeric imputation with missing indicators and one-hot categorical encoding with an explicit missing category and unknown-category handling. Preprocessing is fitted within each training fold and then on the entire training partition for the selected model.

The separate penalty reference is the Laplace-smoothed training penalty goal rate, (goals + 1) / (shots + 2), or unavailable if there are no training penalties. The five main models are not fitted to penalties.

Training outputs:

- `models/uncalibrated/*.joblib`: fitted pipelines with feature-set names and input provenance.
- `models/uncalibrated/training_metadata.json`: seed, fold count, scikit-learn version, input hashes and penalty reference.
- `results/training/*_cv.csv`: candidate hyperparameters and cross-validation scores.
- `results/training/training_summary.csv`: selected configurations and their development CV scores.

No calibration, validation-based method selection or final test scoring occurs in this step. Only load trusted joblib files. Use `--jobs` to change grid-search parallelism if needed.

## Targeted follow-up tuning

Before calibration or held-out scoring, optionally run a single targeted follow-up search:

```bash
python -m src.tune
```

This uses the identical frozen training rows and grouped folds. Only the full-feature logistic and boosting models receive additional candidates, motivated by initial winners at search boundaries. Each grid includes the initial winner; the logistic search adds C values 30, 50 and 100, and boosting examines selected combinations of smaller learning rates and trees, more iterations (up to 500), and L2 regularization. The initial winner's CV score must reproduce before a candidate can replace it. Selection is still by mean grouped CV log-loss, with exact or near ties retaining the original model.

The initial artifacts and results are left unchanged. The complete follow-up model set is saved in `models/tuned/` and its results in `results/tuning/`, including `tuning_comparison.csv` and the two targeted CV tables. Other model configurations are copied unchanged. Use fresh output paths for any deliberate repeat. The extra search budget for full models should be acknowledged as a limitation when interpreting feature ablations. This is adaptive development tuning, not independent evidence of generalization.

If this follow-up run is used, calibrate with `python -m src.calibration --models models/tuned` and evaluate with `python -m src.evaluate --training models/tuned`. Do not perform further tuning based on held-out results.

## Probability calibration

After training, run:

```bash
python -m src.calibration
```

Each base model is fixed. Fit Platt scaling (a sigmoid on clipped raw log-odds with negligible regularization) and isotonic regression (monotone mapping with clipped extrapolation) on non-penalty calibration shots only. Compare the raw, Platt and isotonic variants on the independent validation partition using log-loss and Brier score. Select the method per model and the overall configuration by validation log-loss, breaking exact ties by model and method name. No test predictions or test scores are used for selection.

The script writes five self-contained model/calibrator bundles under `models/calibrated/`, a `selection.json` with the fixed selections and artifact hashes, and `results/calibration/validation_scores.csv` containing all 15 variants. Log-loss probabilities are clipped to [1e-12, 1-1e-12]; Brier scores use the original probabilities.

## Held-out evaluation

After freezing the validation-selected methods and saving the calibrated artifacts, run:

```bash
python -m src.evaluate
python -m pytest -q
```

All 15 variants are evaluated on the same non-penalty test shots. The primary selected variant remains the one chosen by validation log-loss; the test results must not be used to reselect models. The provider comparison uses the identical subset with available StatsBomb xG. Since the provider's training split is not known, its scores are a reference rather than proof of a fully independent head-to-head benchmark.

The evaluation outputs are written to `results/evaluation/`: shot-level predictions, log-loss and Brier scores overall and by competition and shot type, ten equal-width reliability bins (including shot and goal counts), reliability diagrams per model and a matched provider comparison, separate penalty scores and a summary of the evaluated sample. Bins with zero shots have no observed rate. Small groups and sparse bins require cautious interpretation.

Before loading the calibrated bundles, the evaluation verifies the frozen dataset and manifest hashes and calibrated artifact hashes. Load only trusted joblib files. Match-level bootstrap uncertainty and controlled ablation summaries are generated by the analysis step below.

## Ablation and uncertainty analysis

After held-out evaluation, run:

```bash
python -m src.analysis
python -m pytest -q
```

The analysis compares fixed predictions without fitting or reselecting models. The prespecified contrasts are Platt and isotonic versus raw probabilities for each base model; event metadata versus geometry for logistic regression; full versus event features for both algorithms; boosting versus logistic regression on matching feature sets; and the validation-selected variant versus StatsBomb on their common eligible shots. Feature and algorithm contrasts use raw probabilities to avoid confounding them with calibration choices.

Report candidate-minus-reference differences in log-loss and Brier score. Negative values favor the candidate. Paired percentile intervals use 2,000 bootstrap replicates at seed 42, resampling complete matches with replacement separately within each test competition. Each replicate computes the shot-weighted mean difference, accounting for varying match sizes. These 95% intervals are marginal, not adjusted for multiple comparisons, and conditional on the fixed competitions and fitted models. A single-match competition stratum cannot contribute within-competition resampling variability.

Reliability bins are flagged as sparse when they contain fewer than 20 shots, five goals, or five misses; this is a descriptive warning, not a statistical test. High-confidence errors are goals predicted at 0.10 or below and misses predicted at 0.90 or above, using the validation-selected variant. Such events are candidates for inspection, not proof that the individual probability was wrong.

Outputs in `results/analysis/`:

- `paired_comparisons.csv`: paired metric differences and confidence intervals.
- `calibration_bin_audit.csv`: bin support, sparse-bin flags and calibration gaps.
- `high_confidence_errors.csv`: shot identifiers and extreme prediction errors for qualitative review.
- `high_confidence_error_counts.csv`: counts by competition and error category.
- `analysis_summary.json`: analysis settings, selected variant and input provenance.

## Experimental results

The full-corpus run used Python 3.10.8 and the pinned dependencies in `requirements.txt`. All 3,961 listed matches were loaded. Of 101,227 raw shots, 363 penalty-shootout shots and six invalid-location shots were excluded, leaving 100,858 eligible shots from 24 competitions and 80 competition-season entries. There were 11,082 goals, 1,118 in-match penalties, and 99,864 shots with freeze frames. Provider xG was available for every eligible shot.

| Partition | Matches | Non-penalty shots |
| --- | ---: | ---: |
| Training | 2,148 | 54,808 |
| Validation | 460 | 11,613 |
| Calibration | 461 | 11,374 |
| Held-out test | 892 | 21,945 |
| Total | 3,961 | 99,740 |

The initial 140 grouped CV fits and 90 follow-up fits selected full gradient boosting with learning rate 0.05, 200 iterations, 15 maximum leaf nodes and L2 regularization of 1. Its mean CV log-loss was 0.261747 (initially 0.261938). Raw probabilities were selected on the independent validation partition (log-loss 0.257237, Brier 0.073586), before test evaluation.

### Held-out scores

All scores below use the same 21,945 non-penalty shots (2,326 goals). Lower scores are better.

| Model | Raw log-loss | Raw Brier |
| --- | ---: | ---: |
| Logistic, geometry | 0.304791 | 0.086988 |
| Logistic, event | 0.291264 | 0.083409 |
| Logistic, full | 0.280174 | 0.079908 |
| Boosting, event | 0.289636 | 0.083247 |
| Boosting, full (validation-selected) | 0.275975 | 0.079280 |
| StatsBomb xG | 0.278144 | 0.078705 |

The selected model reduces log-loss by approximately 9.45% and Brier score by 8.86% relative to the geometry baseline. Its paired differences against StatsBomb are -0.002169 in log-loss (95% interval [-0.004702, 0.000272]) and +0.000575 in Brier score ([-0.000057, 0.001226]). Neither interval excludes zero; superiority or equivalence is not established.

Event metadata and freeze-frame additions improve both metrics in the paired analysis. No post-hoc calibration variant shows a supported improvement over its corresponding raw model across the 20 calibration-related metric comparisons; 11 marginal intervals indicate deterioration and nine include zero. These are score comparisons, not direct tests of perfect calibration. The selected model has good descriptive agreement in the heavily populated low-probability bins, but high-probability bins have limited support. The intervals are unadjusted for multiplicity, conditional on the selected competitions and fixed models; the extra tuning budget for full models also limits strict ablation interpretation. The provider's training data are unknown.

In-match penalties are scored separately using the training-derived constant probability. The 216 test penalties yield log-loss 0.599707 and Brier 0.203843 versus 0.601257 and 0.204372 for StatsBomb; this comparison is descriptive.

## Reproducing the reported experiment

Run from the repository root in a fresh environment, with no existing generated model directories:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.data_loader --download
python -m src.features
python -m src.split --test-competitions 7 37
python -m src.train
python -m src.tune
python -m src.calibration --models models/tuned
python -m src.evaluate --training models/tuned
python -m src.analysis
```

The frozen manifest verifies the exact feature CSV bytes. Reproduce the original environment and formatting if the SHA-256 check fails; do not silently replace the committed split. The published model snapshots and aggregate results are available in `release/models/` and `release/results/`, separately from the ignored working directories, so a fresh clone can rerun the experiment without overwriting the release. Load only trusted joblib artifacts using the pinned dependencies. Raw data, processed shot tables and individual test predictions are not part of the release; obtain the data from the original source.

## Data attribution

Data source: [StatsBomb Open Data](https://github.com/hudl/open-data), pinned revision `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The data remain subject to the upstream [license](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/LICENSE.pdf).

![StatsBomb logo](https://raw.githubusercontent.com/hudl/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

## Status

Full-corpus training, calibration, held-out evaluation and statistical analysis have been executed. The final model snapshots and aggregate outputs are published under `release/`. All 46 automated tests passed on Python 3.10.8 (Windows); 15 non-fatal dependency warnings were reported. The release includes 50 model and aggregate result files. The optional StatsBomb 360 extension was not implemented.
