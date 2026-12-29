# grain-dryer-xgboost-evaluation

Code and synthetic data for the article *"Session-Based Evaluation of XGBoost and Linear Regression for Estimating the Remaining Paddy Drying Time from Simulated Sensor Data"*.

> **All sensor readings are simulated. No physical IoT device was built or used.**

The study compares an XGBoost Regressor, Linear Regression, and the inverted Newton drying equation for estimating the remaining time until paddy in a 20-ton flat bed dryer reaches 14% moisture content (wet basis). The models are tested on drying sessions not used for training, on sessions outside the training ranges, and with a random row split to show data leakage.

## Contents

| Path | What it holds |
|---|---|
| `src/common.py` | Drying model, sensor error model, and shared helpers |
| `src/01_generate_data.py` | Generates the synthetic dataset (56 sessions × linear/nonlinear, one row per 5 s) |
| `src/02_main_evaluation.py` | Main session split (35 train / 15 test), tuning, test and extrapolation results, random row split, smoothing, RMSE per test session |
| `src/03_repeated_splits.py` | Ten random session splits |
| `src/04_sensitivity_xe.py` | Equilibrium moisture content of 8%, 10%, and 12% |
| `src/05_importance_extrapolation.py` | Permutation importance; estimates for extrapolation sessions E02 and E03 |
| `src/06_newton_baseline.py` | Inverted Newton equation (exact and ±10–20% drying constant); check against a reported LPG dryer |
| `data/sessions_meta.csv` | Initial conditions and duration of every session |
| `data/split_tuning.json` | Training and test sessions of the main split, and the tuned XGBoost settings |
| `results/` | CSV results reported in the article |

The full dataset, `data/sessions_5s.csv.gz` (about 90 MB), is not stored in this repository. Download it from Zenodo (DOI: *to be added*), or generate it again with `src/01_generate_data.py`; the random seeds are fixed, so the file is the same.

## Data columns (`sessions_5s.csv.gz`)

| Column | Meaning | Unit |
|---|---|---|
| `session` | Session ID (`I00`–`I49` in range, `E01`–`E06` extrapolation) | – |
| `shape` | `nonlinear` (Newton model) or `linear` (straight-line variant) | – |
| `t_min` | Elapsed drying time | min |
| `mc` | Simulated moisture content reading | % w.b. |
| `tg` | Simulated grain temperature reading | °C |
| `troom` | Simulated room temperature reading | °C |
| `tair` | Simulated drying air temperature reading | °C |
| `remaining` | True remaining time to 14% (target of the models) | min |
| `mc_true`, `tg_true` | True moisture content and grain temperature, without sensor error | % w.b., °C |
| `group` | `in` (training range) or `ext` (extrapolation) | – |

## How to run

Python 3.10 or later.

```bash
pip install -r requirements.txt
cd src
python 01_generate_data.py
python 02_main_evaluation.py
python 03_repeated_splits.py
python 04_sensitivity_xe.py
python 05_importance_extrapolation.py
python 06_newton_baseline.py
```

The scripts were run with the package versions in `requirements.txt`. Other versions of XGBoost may give slightly different numbers.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0.

## Funding

Center of Research and Community Service (P3M), Politeknik Negeri Indramayu, Hibah PUKTI 2026 (Grant No. 004/DST/PL42/AL.04.03/SIPASTI/2026).
