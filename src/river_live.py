"""Prepares river readings for the app, in the same way as notebooks 02 and 03.

Only the past is used, because a live app cannot see the next reading.
"""
import numpy as np
import pandas as pd

from collect_river_data import KEEP, collect

BAD_STATIONS = ["Ampara", "Thambuththegama", "Weraganthota"]      # same as notebook 02


def download():
    """Get the last few days from the Irrigation Department."""
    df = collect().rename(columns={"CreationDate": "Observation_Time"})
    df["Observation_Time"] = (pd.to_datetime(df["Observation_Time"], unit="ms")
                              + pd.Timedelta(hours=5, minutes=30))          # UTC to Sri Lanka time
    return clean(df[KEEP])


def clean(df):
    df = df[~df["gauge"].isin(BAD_STATIONS)].dropna(subset=["water_level"]).copy()
    df.loc[df["gauge"] == "Thawalama", "basin"] = "Gin Ganga"
    df.loc[df["rain_fall"] > 200, "rain_fall"] = np.nan
    df["rain_fall"] = df["rain_fall"].fillna(0)
    df = df.sort_values(["gauge", "Observation_Time"])
    # two readings within 30 minutes: keep the later one
    gap = df.groupby("gauge")["Observation_Time"].shift(-1) - df["Observation_Time"]
    return df[~(gap < pd.Timedelta(minutes=30))].reset_index(drop=True)


def features(df):
    """One row per station and hour, with the ten features from notebook 03."""
    end = df["Observation_Time"].max().ceil("h")
    parts = []
    for station, d in df.groupby("gauge"):
        d = d.set_index("Observation_Time")
        d["read_at"] = d.index                                    # the real time of each reading
        clock = d.resample("1h", label="right", closed="right")
        h = pd.DataFrame({"level": clock["water_level"].last(), "rain": clock["rain_fall"].sum(),
                          "alert_level": clock["alertpull"].last(), "read_at": clock["read_at"].last()})
        h = h.reindex(pd.date_range(h.index.min(), end, freq="h", name="time"))
        h["has_reading"] = h["level"].notna()
        h["level"] = h["level"].ffill(limit=2)
        h["alert_level"] = h["alert_level"].ffill()
        h["rain"] = h["rain"].fillna(0)
        h["station"], h["basin"] = station, d["basin"].iloc[0]
        parts.append(h.reset_index())
    h = pd.concat(parts, ignore_index=True)
    by_station = h.groupby("station")
    h["gap_to_alert"] = h["alert_level"] - h["level"]
    for n in [1, 3, 6, 12]:
        h[f"rise_{n}h"] = h["level"] - by_station["level"].shift(n)
    for n in [3, 12, 24, 72]:
        h[f"rain_{n}h"] = by_station["rain"].transform(lambda r: r.rolling(n, min_periods=1).sum())
    h["basin_rain_12h"] = h.groupby(["basin", "time"])["rain_12h"].transform("mean")
    return h


def latest(h, now, max_age=3):
    """The newest hour with a real reading at each station, if that reading is at most 3 hours old."""
    recent = h[h["has_reading"] & h["read_at"].between(now - pd.Timedelta(hours=max_age), now)]
    return recent.sort_values("time").groupby("station").tail(1).set_index("station").sort_index()
