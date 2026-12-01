# Clean the flights, add a few columns, add the weather, and save a random sample.
#
# - removes duplicate flights and cancelled / diverted flights (no arrival time, so no delay)
# - adds: previous flight of the same plane late or not, recent delays at the two airports,
#   how busy the airport is, and the weather 1 hour before departure
#   (these need all the flights, so we compute them before taking the sample)
# - keeps 8,000 random flights per month for 2023-2024 and 10,000 per month for 2025
#
# Output: sample/flights_sample.parquet (312,000 flights)
#
# Usage:
#   python src/prepare.py
import glob
import os

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

COLUMNS = ['FlightDate', 'Year', 'Month', 'DayOfWeek', 'Reporting_Airline', 'Tail_Number',
           'Origin', 'Dest', 'CRSDepTime', 'CRSArrTime', 'CRSElapsedTime', 'Distance',
           'DepDel15', 'ArrDel15', 'Cancelled', 'Diverted']


def late_share(places, hours, late, query_places, query_hours):
    """Share of late flights at each place during the 2 hours that end 1 hour before query_hours."""
    counts = pd.DataFrame({'place': places, 'hour': hours, 'late': late}).groupby(['place', 'hour'])['late'].agg(['size', 'sum'])
    n = 0
    k = 0
    for lag in [2, 3]:
        idx = pd.MultiIndex.from_arrays([query_places, query_hours - lag])
        n = n + counts['size'].reindex(idx).fillna(0).values
        k = k + counts['sum'].reindex(idx).fillna(0).values
    return np.where(n > 0, k / np.maximum(n, 1), np.nan)


def prepare_month(path):
    df = pd.read_parquet(path, columns=COLUMNS)
    df = df.drop_duplicates(subset=['FlightDate', 'Reporting_Airline', 'Tail_Number', 'Origin', 'CRSDepTime'])
    df = df.reset_index(drop=True)
    for c in ['Tail_Number', 'Origin', 'Dest', 'Reporting_Airline']:
        df[c] = df[c].astype(str)

    df['dep_hour'] = (df['CRSDepTime'] // 100) % 24
    df['arr_hour'] = (df['CRSArrTime'] // 100) % 24

    # how busy the origin airport is: flights scheduled in the same hour
    df['origin_traffic'] = df.groupby(['Origin', 'FlightDate', 'dep_hour'])['Month'].transform('size')

    # hours counted from the start of the month, in local time
    day = (df['FlightDate'] - df['FlightDate'].min()).dt.days * 24
    dep_h = (day + df['dep_hour']).values
    arr_h = (day + df['arr_hour'] + 24 * (df['CRSArrTime'] < df['CRSDepTime'])).values

    # time difference between the two airports, read from the schedule
    minutes = lambda t: t // 100 * 60 + t % 100
    gap = (minutes(df['CRSArrTime']) - minutes(df['CRSDepTime']) - df['CRSElapsedTime']) % 1440
    gap = np.where(gap > 720, gap - 1440, gap)
    df['tz_gap'] = np.round(gap / 60)
    df['tz_gap'] = df.groupby(['Origin', 'Dest'])['tz_gap'].transform('median').fillna(0)

    # recent delays at the origin (departures) and at the destination (arrivals)
    left_late = ((df['DepDel15'] == 1) | (df['Cancelled'] == 1)).astype(int).values
    arrived_late = ((df['ArrDel15'] == 1) | (df['Cancelled'] == 1) | (df['Diverted'] == 1)).astype(int).values
    df['origin_recent_late'] = late_share(df['Origin'].values, dep_h, left_late, df['Origin'].values, dep_h)
    df['dest_recent_late'] = late_share(df['Dest'].values, arr_h, arrived_late, df['Dest'].values,
                                        dep_h + df['tz_gap'].values.astype(int))

    # keep flights that arrived, then look at the previous flight of the same plane
    df = df[(df['Cancelled'] == 0) & (df['Diverted'] == 0) & df['ArrDel15'].notna()]
    df = df.sort_values(['Tail_Number', 'FlightDate', 'CRSDepTime']).reset_index(drop=True)
    same_plane = (df['Tail_Number'] == df['Tail_Number'].shift()) & (df['FlightDate'] == df['FlightDate'].shift())
    same_plane = same_plane & ~df['Tail_Number'].isin(['None', 'nan', ''])
    df['prev_flight_late'] = np.where(same_plane, df['ArrDel15'].shift(), 0)
    df['leg_of_day'] = df.groupby(['Tail_Number', 'FlightDate']).cumcount() + 1

    return df


def add_weather(flights):
    files = glob.glob('data/weather/*.parquet')
    weather = pd.concat([pd.read_parquet(f).assign(airport=os.path.basename(f)[:3]) for f in files])

    # find each airport's time zone to convert the departure time to UTC
    tf = TimezoneFinder()
    stations = weather.groupby('airport')[['lat', 'lon']].first()
    stations['tz'] = [tf.timezone_at(lat=a, lng=b) for a, b in zip(stations['lat'], stations['lon'])]

    flights['dep_local'] = flights['FlightDate'] + pd.to_timedelta(flights['dep_hour'], unit='h')
    flights['weather_hour'] = pd.NaT
    for airport, idx in flights.groupby('Origin').groups.items():
        if airport in stations.index:
            local = flights.loc[idx, 'dep_local'].dt.tz_localize(stations.loc[airport, 'tz'], ambiguous='NaT', nonexistent='shift_forward')
            flights.loc[idx, 'weather_hour'] = local.dt.tz_convert('UTC').dt.tz_localize(None)
    # weather observed 1 hour before departure
    flights['weather_hour'] = (pd.to_datetime(flights['weather_hour']) - pd.Timedelta(hours=1)).dt.floor('h').astype('datetime64[ns]')

    w = weather[['airport', 'hour', 'thunder', 'snow', 'visibility_mi', 'wind_kt']].copy()
    w['hour'] = w['hour'].astype('datetime64[ns]')
    for side in ['Origin', 'Dest']:
        p = side.lower() + '_'
        flights = flights.merge(w.rename(columns={'airport': side, 'hour': 'weather_hour', 'thunder': p + 'thunder',
                                                  'snow': p + 'snow', 'visibility_mi': p + 'visibility',
                                                  'wind_kt': p + 'wind'}),
                                on=[side, 'weather_hour'], how='left')
        # missing weather: no storm, no snow, normal visibility, typical wind
        flights[p + 'thunder'] = flights[p + 'thunder'].fillna(0)
        flights[p + 'snow'] = flights[p + 'snow'].fillna(0)
        flights[p + 'visibility'] = flights[p + 'visibility'].fillna(10).clip(upper=10)
        flights[p + 'wind'] = flights[p + 'wind'].fillna(flights[p + 'wind'].median()).clip(upper=80)
    return flights


def main():
    samples = []
    for path in sorted(glob.glob('data/parquet/flights_202[345]_*.parquet')):
        month = prepare_month(path)
        n = 10000 if month['Year'].iloc[0] == 2025 else 8000
        samples.append(month.sample(n, random_state=42))
        print(os.path.basename(path), len(month), 'flights')
    flights = pd.concat(samples, ignore_index=True)

    flights = add_weather(flights)

    keep = ['Year', 'Month', 'DayOfWeek', 'Reporting_Airline', 'Origin', 'Dest', 'dep_hour', 'Distance',
            'leg_of_day', 'origin_traffic', 'prev_flight_late', 'origin_recent_late', 'dest_recent_late',
            'origin_thunder', 'origin_snow', 'origin_visibility', 'origin_wind',
            'dest_thunder', 'dest_snow', 'dest_visibility', 'dest_wind', 'ArrDel15']
    flights = flights[keep]
    flights['ArrDel15'] = flights['ArrDel15'].astype(int)

    os.makedirs('sample', exist_ok=True)
    flights.to_parquet('sample/flights_sample.parquet', index=False)
    print('saved', flights.shape)


if __name__ == '__main__':
    main()
