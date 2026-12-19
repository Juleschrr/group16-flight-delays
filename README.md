# Group 16 – JetBlue flight delays

IEOR E4523 Data Analytics & Machine Learning – final project

**Question:** can JetBlue spot a late flight before it takes off? One hour before each departure, we predict which JetBlue flights will land 15+ min late, so the operations team can act early (standby crew, protect connections, warn passengers).

**Short answer:** yes. XGBoost gets an AUC of 0.785 on 2025, a year the models never saw. The riskiest 10% of flights are 78% late, vs 26% on average.

## Data

- **Flights:** Bureau of Transportation Statistics (BTS), all US domestic flights 2023-2025 (20.9M flights)
- **Weather:** hourly observations from the ASOS stations of each airport (FAA / NOAA), downloaded from the Iowa Environmental Mesonet (Iowa State University). 361 airports
- After cleaning we keep JetBlue only: 730k flights. Train on 2023-2024, test on 2025

## What's in here

Read the notebooks in this order:

| File | What it does |
|---|---|
| `01_eda_jetblue.ipynb` | When and where JetBlue flights are late (time of day, month, airport, route, previous flight) |
| `02_eda_weather.ipynb` | How the weather at both airports changes the delay rate |
| `03_models.ipynb` | Our main notebook: the data, the cleaning, the 5 models, their comparison and the business recommendation |
| `04_hyperparameter_tuning.ipynb` | Grid search for random forest and XGBoost (train 2023, validate 2024) |
| `05_cv_tuning.ipynb` | Second check: time-based cross-validation on 2023-2024 |
| `06_airline_benchmark.ipynb` | JetBlue vs other airlines (legacy and low-cost), delay recovery, feature ablation |

`RESEARCH_LOG.md` tells what we tried along the way: what worked, what failed, and why we changed direction.

Other files and folders:

- `src/`: the scripts that build the data (`download.py`, `weather.py`, `prepare.py`)
- `clean_data/jetblue_flights.parquet`: the clean dataset that all notebooks start from
- `eda_charts/`, `model_charts/`, `benchmark_outputs/`: the charts and tables made by the notebooks
- `rf_grid_search_results.csv`, `xgb_grid_search_results.csv`: all grid search results
- `Poster.pptx.png`: our project poster

The AutoGluon test (AUC 0.790, kept as an extra check) is on the `victor` branch.

## How to run it

```
pip install -r requirements.txt
```

**Quick way (recommended):** the clean data is already in the repo, so you can open any notebook and run it. Everything starts from:

```python
import pandas as pd
df = pd.read_parquet('clean_data/jetblue_flights.parquet')
```

**Rebuild everything from scratch:** only needed for the first part of `03_models.ipynb` (raw data) and for `06_airline_benchmark.ipynb` (all airlines). It downloads about 400 MB into `data/` and takes about 1 hour:

```
python src/download.py --year 2023 2024 2025   # flights, 1 file per month
python src/weather.py                          # hourly weather of each airport
python src/prepare.py                          # cleans, adds the weather, keeps JetBlue
```

We do this once in scripts instead of in the notebooks, so we don't wait an hour every time we rerun a notebook and everyone works on the same data.

The column to predict is `ArrDel15` (1 = landed 15+ min late). All the other columns are known 1 hour before departure (explained in `03_models.ipynb`).
