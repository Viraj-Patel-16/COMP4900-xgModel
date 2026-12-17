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

Use Python 3.11 and Git. From the repository root:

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

The data source is [StatsBomb Open Data](https://github.com/hudl/open-data). Use and attribution must follow its published terms. The source is pinned to commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The competition split will be recorded before model training. Published research must credit StatsBomb and include its logo as requested in the upstream terms.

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

Inspect the complete competition audit before selecting at least two held-out competition IDs. Choose them using coverage and class support, not model performance. Replace ID1 and ID2 in the following command with the selected integer IDs:

```bash
python -m src.split --test-competitions ID1 ID2
python -m pytest -q
```

All seasons of the selected competitions are reserved for final testing. Remaining matches are randomly assigned to development training (70%), validation (15%) and calibration (15%), approximately by match count, using seed 42. Every shot from a match belongs to exactly one partition. Model fitting and preprocessing use training matches, hyperparameter tuning uses grouped folds within training, calibration is fitted on the calibration partition, and method selection uses validation. Test data is reserved for final evaluation after all choices are fixed.

The primary analysis uses non-penalty shots. In-match penalties remain assigned to their match's partition for a separate assessment. No stratification or repeated seed searching is performed; each partition must contain both outcomes among non-penalty shots.

The script writes `splits/manifest.json` (seed, held-out competition IDs, match IDs for every partition, and SHA-256 of the feature CSV) and `results/data_audit/split_summary.csv` (coverage and goal balance). Commit the manifest before training. Existing manifests cannot be silently overwritten, and the training/evaluation loaders must verify the feature file hash. The hash describes the exact CSV, including its formatting.

## Status

Data ingestion, auditing, feature engineering and split generation are implemented. The full-corpus audit and final split manifest are pending. Model training and evaluation are not yet implemented.
