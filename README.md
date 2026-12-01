# Group 16 – US flight delays

IEOR E4523 Data Analytics & Machine Learning

**Question:** using only what is known before departure, can we predict if a flight will arrive +15 minutes late?

## What's in here

- `data_preparation.ipynb`: where the data comes from, how we cleaned it, and the sample we use
- `src/`: the scripts that built the sample
  - `download.py`: downloads the flights from BTS (2023+2024+2025)
  - `weather.py`: downloads the hourly weather of each airport
  - `prepare.py`: cleans the flights, adds the weather and takes the sample
- `sample/flights_sample.parquet`: the clean sample (312k flights, 2023-2025, with weather). **Start from this file**


## Start working

```python
import pandas as pd
df = pd.read_parquet('sample/flights_sample.parquet')
```

The column to predict is `ArrDel15` (1 = arrived +15 min late). All the other columns are known before departure (explained at the end of `data_preparation.ipynb`)
