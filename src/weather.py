# Download the hourly weather (2023-2025) of every airport in our flight data.
# Source: Iowa Environmental Mesonet, which keeps the weather reports (METAR)
# recorded at every US airport: https://mesonet.agron.iastate.edu/request/download.phtml
#
# One file per airport in data/weather/, with one row per hour (UTC time):
# temperature, wind, gusts, visibility, rain, and if there was a thunderstorm, snow, fog or rain.
# Takes ~30 min (one airport at a time, the site blocks you if you go too fast).
# If you stop it, run it again and it continues where it stopped.
#
# Usage:
#   python src/weather.py

import glob
import io
import os
import time

import pandas as pd
import requests

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# a few airports have a different weather station code (Hawaii, Alaska, Puerto Rico...)
STATION = {"OGG": "PHOG", "KOA": "PHKO", "LIH": "PHLI", "ITO": "PHTO",
           "SJU": "TJSJ", "BQN": "TJBQ", "PSE": "TJPS", "STT": "TIST", "STX": "TISX",
           "SPN": "PGSN", "PPG": "NSTU",
           "JNU": "PAJN", "FAI": "PAFA", "KTN": "PAKT", "BET": "PABE", "OME": "PAOM",
           "OTZ": "PAOT", "SIT": "PASI", "BRW": "PABR", "CDV": "PACV", "DLG": "PADL",
           "GST": "PAGS", "PSG": "PAPG", "SCC": "PASC", "WRG": "PAWG", "YAK": "PAYA",
           "AZA": "IWA", "SCE": "UNV", "USA": "JQF", "HHH": "HXD", "CLD": "CRQ",
           "FCA": "GPI", "MQT": "SAW", "GUF": "JKA", "YUM": "NYL"}


def get_weather(station):
    params = {"station": station,
              "data": ["tmpf", "sknt", "gust", "vsby", "p01i", "wxcodes"],
              "year1": 2023, "month1": 1, "day1": 1,
              "year2": 2026, "month2": 1, "day2": 1,
              "tz": "Etc/UTC", "format": "onlycomma", "latlon": "yes",
              "missing": "empty", "trace": "0.0001", "report_type": [3, 4]}
    for attempt in range(5):
        r = requests.get(URL, params=params, timeout=300)
        if "Too many requests" in r.text[:200]:
            time.sleep(30)
            continue
        return pd.read_csv(io.StringIO(r.text), low_memory=False)
    return None


def one_row_per_hour(raw):
    raw["hour"] = pd.to_datetime(raw["valid"]).dt.floor("h")
    codes = raw["wxcodes"].fillna("").astype(str)
    raw["thunder"] = codes.str.contains("TS").astype(int)
    raw["snow"] = codes.str.contains("SN").astype(int)
    raw["fog"] = codes.str.contains("FG").astype(int)
    raw["rain"] = codes.str.contains("RA").astype(int)

    hourly = raw.sort_values("valid").groupby("hour").agg(
        temp_f=("tmpf", "last"), wind_kt=("sknt", "max"), gust_kt=("gust", "max"),
        visibility_mi=("vsby", "min"), precip_in=("p01i", "max"),
        thunder=("thunder", "max"), snow=("snow", "max"), fog=("fog", "max"), rain=("rain", "max"))
    hourly = hourly.reset_index()
    hourly["lat"] = raw["lat"].iloc[0]
    hourly["lon"] = raw["lon"].iloc[0]
    return hourly


# list of all airports in our flights
airports = set()
for f in glob.glob("data/parquet/flights_*.parquet"):
    df = pd.read_parquet(f, columns=["Origin", "Dest"])
    airports = airports | set(df["Origin"]) | set(df["Dest"])
airports = sorted(airports)
print(len(airports), "airports")

os.makedirs("data/weather", exist_ok=True)
not_found = []
for code in airports:
    out = f"data/weather/{code}.parquet"
    if os.path.exists(out):
        continue
    raw = get_weather(STATION.get(code, code))
    time.sleep(2)
    if raw is None or len(raw) < 100:
        print(code, "no weather found")
        not_found.append(code)
        continue
    one_row_per_hour(raw).to_parquet(out, index=False)
    print(code, "ok")

print("done. airports without weather:", not_found)
