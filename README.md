# Open, Calibrated xG Model

An expected goals (xG) model for soccer using StatsBomb open event data. This project corresponds to Stage 1 sub-project P2-a of the CARDS soccer analytics research program at Carleton University.

## Objectives

- Compare L2-regularized logistic regression and gradient boosting.
- Evaluate uncalibrated, Platt-calibrated and isotonic-calibrated probabilities.
- Test on held-out competitions using log-loss, Brier score and reliability diagrams.
- Compare predictions with StatsBomb xG on the same eligible shots.
- Measure the contribution of shot-level freeze-frame features.

An exploratory extension tests whether StatsBomb 360 context adds value on the shots that have a 360 frame (see [StatsBomb 360 extension](#statsbomb-360-extension)).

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

The data source is [StatsBomb Open Data](https://github.com/hudl/open-data). Use and attribution must follow its published terms. The source is pinned to commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The competition split is recorded in `splits/manifest.json` (commit `92db612`) before model training. Published research must credit StatsBomb and include its logo as requested in the upstream terms.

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

This produces `data/processed/features.csv` and `results/data_audit/feature_missingness.csv`. All feature calculations are deterministic and use only shot-time information. Coordinates are scaled from StatsBomb's normalized 120 x 80 pitch to an assumed 105 x 68 m pitch, with a centered 7.32 m goal. Distances are therefore standardized estimates, not measurements of each stadium. Floating-point values are written with 10 significant digits so the feature file is byte-identical on every operating system.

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

The script writes `splits/manifest.json` (seed, held-out competition IDs, match IDs for every partition, and SHA-256 of the feature CSV) and `results/data_audit/split_summary.csv` (coverage and goal balance). Commit the manifest before training. Existing manifests cannot be silently overwritten, and the training/evaluation loaders must verify the feature file hash. CSV and JSON files are hashed after normalizing line endings to LF, so Windows, macOS and Linux checkouts produce the same hashes; all text outputs are written with LF endings and `.gitattributes` keeps them that way in the repository.

## Model training

After freezing and committing the actual split manifest, run:

```bash
python -m src.train
python -m pytest -q
```

Five uncalibrated configurations are fitted: logistic regression with geometry, event and full feature sets, and histogram-based gradient boosting with event and full feature sets. Each uses the same non-penalty training shots and five match-grouped cross-validation folds. Hyperparameters are selected by mean fold log-loss; mean fold Brier score is recorded as a secondary metric.

Logistic regression uses L2 regularization (C in 0.01, 0.1, 1, 10). Continuous inputs (distance, angle and the freeze-frame distances) enter through additive cubic splines with five knots, so the interpretable baseline can bend with distance and angle; binary flags and defender counts stay linear, and missingness indicators are kept outside the splines. Gradient boosting searches learning rates 0.05 and 0.1, maximum leaf counts 15 and 31, and 100 and 200 iterations. Automatic early stopping is disabled so no ungrouped internal validation split is used. Both use median numeric imputation with missing indicators and one-hot categorical encoding with an explicit missing category and unknown-category handling. Preprocessing is fitted within each training fold and then on the entire training partition for the selected model.

The separate penalty reference is the Laplace-smoothed training penalty goal rate, (goals + 1) / (shots + 2), or unavailable if there are no training penalties. The five main models are not fitted to penalties.

Training outputs:

- `models/uncalibrated/*.joblib`: fitted pipelines with feature-set names and input provenance.
- `models/uncalibrated/training_metadata.json`: seed, fold count, scikit-learn version, input hashes and penalty reference.
- `results/training/*_cv.csv`: candidate hyperparameters and cross-validation scores.
- `results/training/training_summary.csv`: selected configurations and their development CV scores.

No calibration, validation-based method selection or final test scoring occurs in this step. Only load trusted joblib files. Use `--jobs` to change grid-search parallelism if needed.

## Targeted follow-up tuning

Before calibration or held-out scoring, run a single follow-up search:

```bash
python -m src.tune
```

This uses the identical frozen training rows and grouped folds. All five configurations receive the same algorithm-specific follow-up grid, so feature-set ablations are not confounded by unequal search effort. Each grid includes the initial winner; the logistic search adds C values 0.003, 0.03, 0.3, 3, 30 and 100 (between and beyond the initial grid), and boosting examines selected combinations of smaller learning rates and trees, more iterations (up to 500), and L2 regularization. The initial winner's CV score must reproduce before a candidate can replace it. Selection is still by mean grouped CV log-loss, with exact or near ties retaining the original model.

The initial artifacts and results are left unchanged. The complete follow-up model set is saved in `models/tuned/` and its results in `results/tuning/`, including `tuning_comparison.csv` and one targeted CV table per configuration. Use fresh output paths for any deliberate repeat. This is adaptive development tuning, not independent evidence of generalization.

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

The evaluation outputs are written to `results/evaluation/`: shot-level predictions, scores overall and by competition and shot type, ten equal-width reliability bins (including shot and goal counts), ten equal-count bins (`reliability_bins_quantile.csv`), reliability diagrams per model, matched provider comparisons with equal-width and equal-count bins, separate penalty scores and a summary of the evaluated sample. Bins with zero shots have no observed rate. Small groups and sparse bins require cautious interpretation.

Each row of `test_scores.csv` reports:

- `log_loss` and `brier`: proper scoring rules (lower is better).
- `roc_auc`: ranking quality only; it ignores calibration.
- `mean_bias`: mean predicted probability minus observed goal rate.
- `calibration_intercept` and `calibration_slope`: a logistic recalibration of outcomes on the predicted log-odds. Perfect calibration gives 0 and 1; a slope below 1 means predictions are too extreme.
- `ece_uniform` and `ece_quantile`: shot-weighted mean absolute gap between predicted and observed rates over equal-width and equal-count bins.
- `brier_reliability`, `brier_resolution` and `brier_uncertainty`: a binned Murphy decomposition over the equal-count bins. It ignores variation inside each bin, so it is an approximation and need not reproduce the exact Brier ranking.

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

The reported run used Python 3.11.18 on Linux and the pinned dependencies in `requirements.txt`; the data audit is identical to the original Windows run on Python 3.10.8. All 3,961 listed matches were loaded. Of 101,227 raw shots, 363 penalty-shootout shots and six invalid-location shots were excluded, leaving 100,858 eligible shots from 24 competitions and 80 competition-season entries. There were 11,082 goals, 1,118 in-match penalties, and 99,864 shots with freeze frames. Provider xG was available for every eligible shot.

| Partition | Matches | Non-penalty shots |
| --- | ---: | ---: |
| Training | 2,148 | 54,808 |
| Validation | 460 | 11,613 |
| Calibration | 461 | 11,374 |
| Held-out test | 892 | 21,945 |
| Total | 3,961 | 99,740 |

The initial 140 grouped CV fits and 245 follow-up fits selected full gradient boosting with learning rate 0.05, 200 iterations, 15 maximum leaf nodes and L2 regularization of 1. Its mean CV log-loss was 0.261813 (initially 0.262030). Raw probabilities were selected on the independent validation partition (log-loss 0.257405, Brier 0.073617), before test evaluation.

### Held-out scores

All scores below use the same 21,945 non-penalty shots (2,326 goals). Raw (uncalibrated) probabilities are shown; lower log-loss, Brier and ECE are better, higher AUC is better, and a calibration slope of 1 is ideal.

| Model | Log-loss | Brier | ROC-AUC | Calibration slope | ECE (equal-count) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic, geometry | 0.304703 | 0.086828 | 0.7253 | 0.902 | 0.0093 |
| Logistic, event | 0.291587 | 0.083305 | 0.7650 | 0.898 | 0.0064 |
| Logistic, full | 0.280037 | 0.079535 | 0.7901 | 0.931 | 0.0049 |
| Boosting, event | 0.289575 | 0.083200 | 0.7684 | 0.928 | 0.0077 |
| Boosting, full (validation-selected) | 0.275995 | 0.079343 | 0.7972 | 0.956 | 0.0075 |
| StatsBomb xG | 0.278144 | 0.078705 | 0.7912 | 0.955 | 0.0096 |

The selected model reduces log-loss by approximately 9.42% and Brier score by 8.62% relative to the geometry baseline. Its paired differences against StatsBomb are -0.002149 in log-loss (95% interval [-0.004679, 0.000237]) and +0.000638 in Brier score ([-0.000002, 0.001292]). Neither interval excludes zero; superiority or equivalence is not established. The selected model ranks shots slightly better (AUC 0.797 vs 0.791) and has almost no overall bias (mean bias +0.00002 vs -0.0058 for StatsBomb, which under-predicts on these competitions), while StatsBomb's small Brier advantage appears to come from more confident predictions for the clearest chances (39 of its test predictions exceed 0.9, against 14 for the selected model).

By competition, the selected model is well calibrated on Ligue 1 (slope 1.04) but too extreme on the FA Women's Super League (slope 0.89); StatsBomb shows a similar but smaller pattern (1.01 and 0.91).

Event metadata and freeze-frame additions improve both log-loss and Brier in the paired analysis, for both algorithms. With equal follow-up tuning for every configuration, boosting improves log-loss over the spline logistic model on matching feature sets, but its Brier differences include zero. No post-hoc calibration variant shows a supported improvement over its corresponding raw model across the 20 calibration-related metric comparisons; 12 marginal intervals indicate deterioration and eight include zero. Isotonic regression lowers the calibration slope of every model, consistent with overfitting the calibration partition. The intervals are unadjusted for multiplicity and conditional on the selected competitions and fixed models. The provider's training data are unknown.

In-match penalties are scored separately using the training-derived constant probability. The 216 test penalties yield log-loss 0.599707 and Brier 0.203843 versus 0.601257 and 0.204372 for StatsBomb; this comparison is descriptive.

### Revision history of the experiment

The first held-out evaluation (the release in the commit "Publish trained models and final experimental results") used linear logistic terms and gave the follow-up search only to the full-feature models. After that evaluation, the logistic baseline was changed to additive splines, every configuration received the same follow-up search, calibration metrics were added, and hashing was made platform-independent. Validation still made every selection, but the test set had already been scored once, so the revised comparisons should be read as a post-hoc robustness check rather than a preregistered result. The headline conclusions did not change: the selected model is the same configuration, and its test log-loss moved from 0.275975 to 0.275995.

## StatsBomb 360 extension

This exploratory extension asks whether StatsBomb 360 context improves held-out scores. It was designed after the main results above were final and does not change them. Run it after the main pipeline:

```bash
python -m src.three_sixty --download
python -m pytest -q
```

`--download` adds `data/three-sixty/` to the pinned data checkout; omit it on later runs. The command builds `data/processed/three_sixty_features.csv`, trains the 360 models into `models/three_sixty/` and writes results to `results/three_sixty/`. It reuses the frozen split, the model pipelines and initial hyperparameter grids of `src.train`, and the match bootstrap of `src.analysis`, and it refuses to run if the released model was trained on different inputs.

### Features

360 frames attach to selected events every player in the camera's view (teammate, keeper and actor flags, no identities) and the polygon of the visible pitch area. For each shot whose own event has a 360 frame, the extension adds:

| Feature | Meaning |
| --- | --- |
| `visible_area_m2` | Area of the visible pitch polygon (camera coverage). |
| `cone_visible_fraction` | Share of the shot-to-goalposts triangle inside the visible area, so the reliability of the defender counts is known. |
| `goal_side_opponents_360` | Outfield opponents closer to the goal line than the shooter. |
| `pressure_opponents_360` | Outfield opponents within 3 m of the shooter. |
| `cone_opponents_360` | Outfield opponents inside the shooting cone, counting players the shot freeze frame may not identify. |
| `keypass_goal_side_opponents_360` | Outfield opponents goal-side of the ball at the shot's key pass, from that pass's 360 frame; missing when there is no key pass or no frame. |

These six columns are added to the 12 full-feature inputs (feature set `full360`). They never enter `features.csv`, so the main experiment's hashes are unaffected. One 360 file at the pinned revision (`3845506.json`, UEFA Women's Euro 2022, a training match) is not valid JSON; it is listed in `summary.json` and its shots count as having no 360 frame.

### Design

360 frames exist for 6,475 training, 1,196 validation, 1,120 calibration and 1,441 test non-penalty shots. All 1,441 test shots are Ligue 1 (2021/22 and 2022/23, 57 matches); the FA WSL has no 360 data. Two comparisons are made, each with and without the 360 columns and with identical grids:

1. **Matched subset training:** logistic and boosting models trained only on the 6,475 training shots that have a 360 frame.
2. **All training shots:** the same configurations trained on all 54,808 training shots, with the 360 columns missing (imputed, with indicators) where no frame exists. This comparison was added after the subset-only results had been seen.

Both are scored on the 1,441 test shots with a 360 frame, alongside the released main model and StatsBomb xG; the all-shots models are also scored on every test shot. Calibration is not refitted, since raw probabilities were selected in the main experiment.

### Results

Scores on the 1,441 360-framed test shots (169 goals). Lower log-loss and Brier are better.

| Model | Training shots | Log-loss | Brier | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic, full | 6,475 | 0.280783 | 0.081871 | 0.8214 |
| Logistic, full + 360 | 6,475 | 0.278818 | 0.081528 | 0.8263 |
| Boosting, full | 6,475 | 0.289120 | 0.084585 | 0.8092 |
| Boosting, full + 360 | 6,475 | 0.285349 | 0.083307 | 0.8140 |
| Logistic, full | 54,808 | 0.275216 | 0.080229 | 0.8328 |
| Logistic, full + 360 | 54,808 | 0.273646 | 0.079975 | 0.8358 |
| Boosting, full | 54,808 | 0.276940 | 0.080981 | 0.8289 |
| Boosting, full + 360 | 54,808 | 0.277363 | 0.081166 | 0.8293 |
| Released main model | 54,808 | 0.276772 | 0.080794 | 0.8279 |
| StatsBomb xG | — | 0.279537 | 0.081977 | 0.8319 |

Paired match-bootstrap differences (360 minus no 360) with 95% intervals:

| Training set | Algorithm | Log-loss difference | Brier difference |
| --- | --- | --- | --- |
| 360 subset | Logistic | -0.001966 [-0.004262, 0.000099] | -0.000344 [-0.001039, 0.000298] |
| 360 subset | Boosting | -0.003771 [-0.007936, 0.000486] | -0.001278 [-0.002676, 0.000092] |
| All shots | Logistic | -0.001570 [-0.003254, 0.000173] | -0.000254 [-0.000673, 0.000177] |
| All shots | Boosting | +0.000423 [-0.001776, 0.002547] | +0.000185 [-0.000468, 0.000826] |

- The 360 columns lower both scores in three of the four comparisons, but every interval includes zero, and grouped cross-validation on the training data shows no consistent gain (the 360 columns worsen CV log-loss in three of the four configurations). The evidence does not support a reliable improvement from 360 context on this sample.
- Training-set size matters far more: boosting trained on all shots beats the same configuration trained on the 360 subset by 0.012180 log-loss ([-0.019190, -0.005150]) and 0.003604 Brier ([-0.005856, -0.001431]) on the same test shots.
- Adding the 360 columns to the all-shots models leaves scores on all 21,945 test shots essentially unchanged (log-loss differences of -0.00015 for both algorithms, intervals including zero), so the missing 360 values do not harm shots without a frame.
- On these Ligue 1 shots every model has a calibration slope above 1 (between 1.03 and 1.21), meaning predictions are too cautious for this subset, the opposite of the FA WSL pattern in the main results.

Limitations: the test subset is one competition and 1,441 shots, so intervals are wide; 360 frames cover only the broadcast view; the comparisons were chosen after the main results, and the all-shots comparison after the subset-only results, so the extension is exploratory. Aggregate outputs are published in `release/results/three_sixty/` and the fitted models in `release/models/three_sixty/`.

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
python -m src.three_sixty --download   # optional 360 extension
```

The frozen manifest verifies the exact feature CSV bytes. Reproduce the original environment and formatting if the SHA-256 check fails; do not silently replace the committed split. The published model snapshots and aggregate results are available in `release/models/` and `release/results/`, separately from the ignored working directories, so a fresh clone can rerun the experiment without overwriting the release. Load only trusted joblib artifacts using the pinned dependencies. Raw data, processed shot tables and individual test predictions are not part of the release; obtain the data from the original source.

## Data attribution

Data source: [StatsBomb Open Data](https://github.com/hudl/open-data), pinned revision `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The data remain subject to the upstream [license](https://github.com/hudl/open-data/blob/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/LICENSE.pdf).

![StatsBomb logo](https://raw.githubusercontent.com/hudl/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

## Status

Full-corpus training, calibration, held-out evaluation and statistical analysis have been executed. The final model snapshots and aggregate outputs are published under `release/`. All 64 automated tests passed on Python 3.11.18 (Linux); the remaining warnings come from dependencies. The release includes 68 model and aggregate result files. The StatsBomb 360 extension has been run as an exploratory analysis; it found no reliable improvement from 360 context.
