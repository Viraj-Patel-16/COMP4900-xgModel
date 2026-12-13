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

The data source is [StatsBomb Open Data](https://github.com/statsbomb/open-data). Use and attribution must follow its published terms. The source revision and competition split will be recorded before model training.

Shot outcomes and provider xG are excluded from model inputs. Model tuning and calibration use development data only; final evaluation uses separate held-out competitions. Provider xG is an external reference, not a training feature.

## Status

Initial repository and environment setup. Data ingestion, model training and evaluation are not yet implemented.
