"""Collect hourly weather for every river station, from the free Open-Meteo service.
Run:  python src/collect_weather_data.py
Weather data by Open-Meteo.com (CC BY 4.0). Credit it in your report.
"""
import time
import requests
import pandas as pd

GAUGES = ("https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services/"
          "gauges_2_view/FeatureServer/0/query")
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
START = "2026-02-12"      # one week before the first river reading
# The river service gives Horowpothana a location beside Colombo. The town is in Anuradhapura
# district, so I use its approximate position instead.
FIXED_PLACES = {"Horowpothana": (8.58, 80.87)}
VARIABLES = ["precipitation", "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm"]


def station_places():
    """Ask the river service where each station is (latitude, longitude)."""
    places, offset = {}, 0
    while True:
        r = requests.get(GAUGES, timeout=60, params={
            "where": "1=1", "outFields": "gauge", "returnGeometry": "true", "outSR": 4326,
            "f": "json", "orderByFields": "OBJECTID ASC",
            "resultOffset": offset, "resultRecordCount": 2000})
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(data["error"])
        page = data.get("features", [])
        for f in page:
            g = f.get("geometry") or {}
            if g.get("x") and g.get("y"):
                places[f["attributes"]["gauge"]] = (g["y"], g["x"])
        if not page or not data.get("exceededTransferLimit"):
            return places
        offset += len(page)


def weather(lat, lon, end):
    for attempt in range(4):
        r = requests.get(WEATHER, timeout=120, params={
            "latitude": lat, "longitude": lon, "start_date": START, "end_date": end,
            "hourly": ",".join(VARIABLES), "timezone": "GMT"})
        if r.status_code == 429:       # asked too fast: wait a minute, try again
            print("  waiting a minute...")
            time.sleep(61)
            continue
        r.raise_for_status()
        return pd.DataFrame(r.json()["hourly"])
    raise RuntimeError("the weather service is still busy, try again later")


if __name__ == "__main__":
    places = station_places()
    print("stations with a location:", len(places))
    if not places:
        raise SystemExit("The river service gave no locations.")
    places.update({n: p for n, p in FIXED_PLACES.items() if n in places})
    for name, (lat, lon) in places.items():
        if not (5.5 < lat < 10.2 and 79.3 < lon < 82.2):
            print("CHECK: this location is outside Sri Lanka:", name, lat, lon)

    end = (pd.Timestamp.now() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tables = []
    for number, (name, (lat, lon)) in enumerate(places.items(), 1):
        d = weather(lat, lon, end)
        d.insert(0, "gauge", name)
        d.insert(1, "latitude", lat)
        d.insert(2, "longitude", lon)
        tables.append(d)
        print(number, name, len(d), "hours")
        time.sleep(1)                  # be polite to the free service

    df = pd.concat(tables, ignore_index=True)
    # GMT to Sri Lankan time
    df["time"] = pd.to_datetime(df["time"]) + pd.Timedelta(hours=5, minutes=30)
    df = df.dropna(subset=VARIABLES, how="all")   # the last days may not be ready yet
    df.to_csv("data/raw/weather_collected_by_me.csv", index=False)
    print("rows:", len(df), "| stations:", df["gauge"].nunique())
    print("from", df["time"].min(), "to", df["time"].max())
    print("missing values:", df[VARIABLES].isna().sum().to_dict())
