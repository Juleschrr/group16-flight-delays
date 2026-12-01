# Download the BTS flight data, one file per month.
# Source: https://www.transtats.bts.gov (Reporting Carrier On-Time Performance)
#
# Each month is a zip of ~30 MB with 109 columns. We keep the 29 columns we need
# and save the month as a parquet file in data/parquet/ (much smaller and faster to read).
#
# Usage:
#   python src/download.py --year 2023 2024 2025
#   python src/download.py --year 2024 --months 8

import argparse
import io
import os
import time
import zipfile

import pandas as pd
import requests

URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{}_{}.zip"

KEEP = ["FlightDate", "Year", "Month", "DayofMonth", "DayOfWeek",
        "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
        "Origin", "Dest", "OriginState", "DestState",
        "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
        "DepDelay", "DepDel15", "ArrDelay", "ArrDelayMinutes", "ArrDel15",
        "Cancelled", "CancellationCode", "Diverted",
        "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]


def download_month(year, month):
    out = f"data/parquet/flights_{year}_{month:02d}.parquet"
    if os.path.exists(out):
        print(year, month, "already downloaded")
        return

    print(year, month, "downloading...")
    for attempt in range(3):
        try:
            r = requests.get(URL.format(year, month), timeout=300)
            r.raise_for_status()
            break
        except requests.RequestException:
            print("  failed, trying again in 10 s")
            time.sleep(10)

    # the zip contains one csv
    z = zipfile.ZipFile(io.BytesIO(r.content))
    csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(z.open(csv_name), usecols=KEEP, low_memory=False)

    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    for col in ["Reporting_Airline", "Origin", "Dest", "OriginState", "DestState", "CancellationCode", "Tail_Number"]:
        df[col] = df[col].astype("category")
    df["Flight_Number_Reporting_Airline"] = df["Flight_Number_Reporting_Airline"].astype("Int32")

    os.makedirs("data/parquet", exist_ok=True)
    df.to_parquet(out, index=False)
    print(year, month, len(df), "flights saved")


parser = argparse.ArgumentParser()
parser.add_argument("--year", type=int, nargs="+", default=[2025])
parser.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
args = parser.parse_args()

for year in args.year:
    for month in args.months:
        try:
            download_month(year, month)
        except Exception as e:
            print(year, month, "FAILED:", e)
