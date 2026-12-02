# Group 16 – JetBlue flight delays

IEOR E4523 Data Analytics & Machine Learning

**Question:** can JetBlue airline identify, a few hours before departure, which of its flights will arrive 15+ min late, so its operations team can act early (standby crew, protect connections, warn passengers)?

## What's in here

- `data_preparation.ipynb`: where the data comes from, how we cleaned it, and the data we use
- `src/`: the scripts that built the data
  - `download.py`: downloads the flights from BTS (2023+2024+2025)
  - `weather.py`: downloads the hourly weather of each airport
  - `prepare.py`: cleans the flights, adds the weather and keeps JetBlue
- `clean_data/jetblue_flights.parquet`: the clean data (all 730k JetBlue flights, 2023-2025, with weather) **Start from this file**


## Start working

```python
import pandas as pd
df = pd.read_parquet('clean_data/jetblue_flights.parquet')
```

The column to predict is `ArrDel15` (1 = arrived +15 min late). All the other columns are known before departure (explained at the end of `data_preparation.ipynb`)
