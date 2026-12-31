"""Collect Sri Lanka river gauge readings from the Irrigation Department's public map service.
Run:  pip install requests pandas   then   python src/collect_river_data.py
Source method: github.com/hhumal/Irrigation-Dept-Manual-River-Gauge-Readings (MIT). Credit it in your report.
"""
import os
import requests
import pandas as pd

URL = ("https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services/"
       "gauges_2_view/FeatureServer/0/query")
OUT = "data/raw/river_gauges_collected_by_me.csv"
KEEP = ["basin", "gauge", "Observation_Time", "water_level", "rain_fall",
        "alertpull", "minorpull", "majorpull"]


def collect():
    rows, offset = [], 0
    while True:
        r = requests.get(URL, timeout=60, params={
            "where": "1=1", "outFields": "*", "f": "json",
            "orderByFields": "OBJECTID ASC",
            "resultOffset": offset, "resultRecordCount": 2000})
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(data["error"])
        page = [f["attributes"] for f in data.get("features", [])]
        rows += page
        print("downloaded", len(rows))
        if not page or not data.get("exceededTransferLimit"):
            return pd.DataFrame(rows)
        offset += len(page)      # next page


if __name__ == "__main__":
    df = collect().rename(columns={"CreationDate": "Observation_Time"})
    # the service gives UTC milliseconds; Sri Lanka is UTC+5:30
    df["Observation_Time"] = (pd.to_datetime(df["Observation_Time"], unit="ms")
                              + pd.Timedelta(hours=5, minutes=30))
    df = df[[c for c in KEEP if c in df.columns]]
    # the service only holds about the last 7 days, so add to what I collected before
    if os.path.exists(OUT):
        before = pd.read_csv(OUT)
        before["Observation_Time"] = pd.to_datetime(before["Observation_Time"], format="mixed")
        df = pd.concat([before, df])
    df = df.drop_duplicates(["gauge", "Observation_Time"], keep="last")
    df = df.sort_values(["gauge", "Observation_Time"])
    df.to_csv(OUT, index=False)
    print("rows:", len(df), "stations:", df["gauge"].nunique())
    print("from", df["Observation_Time"].min(), "to", df["Observation_Time"].max())
