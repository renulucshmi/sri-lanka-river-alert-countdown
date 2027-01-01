"""Sri Lanka river alert countdown: the app.   Run it with:  streamlit run app.py"""
import pickle
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, "src")      # shared code is in src
from river_live import download, features, latest
from river_model import FEATURES, hours_if_alert, one_chance, pushes

NAMES = {"gap_to_alert": "Metres left before alert", "rise_1h": "Rise in 1 h (m)", "rise_3h": "Rise in 3 h (m)",
         "rise_6h": "Rise in 6 h (m)", "rise_12h": "Rise in 12 h (m)", "rain_3h": "Rain in 3 h (mm)",
         "rain_12h": "Rain in 12 h (mm)", "rain_24h": "Rain in 24 h (mm)", "rain_72h": "Rain in 72 h (mm)",
         "basin_rain_12h": "River basin rain in 12 h (mm)"}
BLUE, ORANGE, GREY = "#1F5FA8", "#C44E00", "#8A8A8A"
ORDER = ["On alert", "Warning", "Rising, no warning", "Not rising fast", "No recent reading"]
EXAMPLES = {"Caught alert: Putupaula": ("Putupaula", "2026-10-26 17:00"),
            "False warning: Thaldena": ("Thaldena", "2026-12-30 03:00"),
            "Choose my own time": (None, "2026-11-28 12:00")}

st.set_page_config(page_title="River alert countdown", page_icon="🌊", layout="wide")


# ---------- load once and remember ----------
@st.cache_resource
def load_model():
    with open("model/river_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def usual_push():
    """The average training row: every push is measured from here."""
    data = pd.read_csv("data/processed/river_features.csv")
    return pushes(load_model()["ebm"], data[data["split"] == "train"]).mean(axis=0)

@st.cache_data
def old_readings():
    return pd.read_csv("data/processed/river_clean.csv", parse_dates=["Observation_Time"])

@st.cache_data(ttl=600, show_spinner="Getting the newest readings...")
def live_readings():
    """Returns (readings, problem). A problem is also remembered for 10 minutes, so the app stays fast."""
    try:
        return download(), None
    except Exception as error:                # no internet, or the service is down
        return None, type(error).__name__

saved = load_model()
ebm, forest, line = saved["ebm"], saved["survival_forest"], saved["warning_line"]


# ---------- which time do we look at? ----------
st.title("Sri Lanka river alert countdown")
st.caption("Will a rising river reach its alert level in the next 12 hours?")
st.warning("Student project, not an official flood warning. In danger, follow the Disaster Management Centre "
           "(call 117) and the Irrigation Department.")

live, problem = live_readings()

with st.sidebar:
    mode = st.radio("Readings", ["Live now", "Replay a past day"], index=0 if problem is None else 1)
    wanted = None
    if mode == "Replay a past day":
        example = st.selectbox("Example", list(EXAMPLES))
        wanted, when = EXAMPLES[example]
        now = pd.Timestamp(when)
        if wanted is None:
            day = st.date_input("Day", now, min_value=pd.Timestamp("2026-10-16"),
                                max_value=old_readings()["Observation_Time"].max())
            now = pd.Timestamp(day) + pd.Timedelta(hours=st.slider("Hour", 0, 23, 12))
        st.caption("The model never trained on these months (from 16 October).")
    elif st.button("Refresh"):
        live_readings.clear()
        st.rerun()

if mode == "Live now":
    if problem:
        st.error("Could not get live readings. Choose **Replay a past day** on the left.")
        st.caption(f"Reason: {problem}")
        st.stop()
    readings = live
    now = pd.Timestamp.now(tz="Asia/Colombo").tz_localize(None)
else:
    if problem:
        st.info("Live readings are not available right now, so the app shows a past day.")
    everything = old_readings()
    time = everything["Observation_Time"]
    readings = everything[(time > now - pd.Timedelta(days=6)) & (time <= now)]
if readings.empty:
    st.error("There are no readings for this time.")
    st.stop()


# ---------- predict ----------
hourly = features(readings)
table = latest(hourly, now)
table["chance"] = np.nan
table["hours_left"] = np.nan
full = table[FEATURES].notna().all(axis=1)
use = full & (table["gap_to_alert"] > 0) & (table["rise_3h"] >= 0.2)      # the model learned only from these moments
if use.any():
    table.loc[use, "chance"] = one_chance(ebm, table[use])
    table.loc[use, "hours_left"] = hours_if_alert(forest, table[use]).astype(float)

table["status"] = np.select(
    [table["gap_to_alert"] <= 0, table["chance"] >= line, use, full],
    ["On alert", "Warning", "Rising, no warning", "Not rising fast"], "No recent reading")
silent = sorted(set(readings["gauge"]) - set(table.index))
everyone = pd.concat([table, pd.DataFrame({"status": "No recent reading"}, index=silent)])
everyone["status"] = pd.Categorical(everyone["status"], ORDER, ordered=True)
everyone = everyone.sort_values(["status", "chance"], ascending=[True, False])


# ---------- show ----------
tab_all, tab_one, tab_model = st.tabs(["All rivers", "One river", "About the model"])

with tab_all:
    st.write(f"Time shown: **{now:%d %b %Y, %H:%M}**")
    for box, status in zip(st.columns(len(ORDER)), ORDER):
        box.metric(status, int((everyone["status"] == status).sum()))
    show = everyone.rename_axis("Station").reset_index()
    show["chance"] = show["chance"] * 100
    show["last_reading"] = show["Station"].map(readings.groupby("gauge")["Observation_Time"].max())
    st.dataframe(
        show[["Station", "status", "chance", "level", "gap_to_alert", "rise_3h", "last_reading", "basin"]],
        hide_index=True, width="stretch", height=460,
        column_config={"basin": "River", "status": "Status",
                       "chance": st.column_config.ProgressColumn("Chance of alert in 12 h", format="%.0f%%",
                                                                 min_value=0, max_value=100),
                       "level": st.column_config.NumberColumn("Level (m)", format="%.2f"),
                       "gap_to_alert": st.column_config.NumberColumn("Metres left", format="%.2f"),
                       "rise_3h": st.column_config.NumberColumn("Rise in 3 h (m)", format="%.2f"),
                       "last_reading": st.column_config.DatetimeColumn("Last reading", format="D MMM, HH:mm")})
    st.caption(f"A **warning** means the chance is {line:.0%} or more. The line is low on purpose, because missing a "
               "flood is worse than a false warning. In testing, about 3 in 4 hourly warnings were false. "
               "There is no chance for rivers that rose less than 0.2 m in 3 hours, because the model learned "
               "only from rising rivers.")

with tab_one:
    names = list(table.reindex([s for s in everyone.index if s in table.index]).index)
    if not names:
        st.info("No station has a reading from the last 3 hours.")
        st.stop()
    station = st.selectbox("Station", names, index=names.index(wanted) if wanted in names else 0,
                           key=f"station {mode} {now if mode != 'Live now' else ''}")
    r = table.loc[station]
    a, b, c, d = st.columns(4)
    a.metric("Status", r["status"])
    b.metric("Chance of alert in 12 h", "–" if pd.isna(r["chance"]) else f"{r['chance']:.0%}")
    c.metric("Level (m)", f"{r['level']:.2f}")
    d.metric("Metres left", f"{r['gap_to_alert']:.2f}")
    if pd.notna(r["hours_left"]):
        st.write(f"If an alert comes in the next 48 hours, it would be in about **{r['hours_left']:.0f} hours**. "
                 "This is a rough guide: in testing it was wrong by about 10 hours on average.")
    if pd.notna(r["rise_1h"]) and abs(r["rise_1h"]) > 1:
        st.info("The level changed by more than 1 m in one hour. It may be real, or a typing mistake in the reading.")

    # the level in the last 3 days
    past = readings[(readings["gauge"] == station) & (readings["Observation_Time"] > now - pd.Timedelta(days=3))]
    level = alt.Chart(past).mark_line(color=BLUE, point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("Observation_Time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True)),
        y=alt.Y("water_level:Q", title="Water level (m)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Observation_Time:T", format="%d %b %H:%M", title="Time"),
                 alt.Tooltip("water_level:Q", format=".2f", title="Level (m)")])
    limit = pd.DataFrame({"y": [r["alert_level"]], "text": ["Alert level"]})
    rule = alt.Chart(limit).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(y="y:Q")
    text = alt.Chart(limit).mark_text(color=ORANGE, align="left", dx=5, dy=-8, fontSize=13).encode(
        x=alt.value(0), y="y:Q", text="text:N")
    st.subheader("Water level, last 3 days")
    st.altair_chart((level + rule + text).properties(height=280), width="stretch")

    if mode != "Live now":
        later = everything[(everything["gauge"] == station) & (time > now) & (time <= now + pd.Timedelta(hours=48))]
        hit = later[later["water_level"] >= later["alertpull"]]
        with st.expander("What really happened next?"):
            if r["gap_to_alert"] <= 0:
                st.write("The river was already on alert.")
            elif len(hit):
                wait = (hit["Observation_Time"].iloc[0] - now) / pd.Timedelta(hours=1)
                st.write("The river reached its alert level **less than 1 hour later**." if wait < 1 else
                         f"The river reached its alert level about **{wait:.0f} hours later**.")
            elif len(later):
                # say "no alert" only if the readings really cover the 48 hours
                times = [now, *later["Observation_Time"], now + pd.Timedelta(hours=48)]
                longest = max(b - a for a, b in zip(times, times[1:])) / pd.Timedelta(hours=1)
                if longest <= 6:
                    st.write("The readings show **no alert** in the next 48 hours.")
                else:
                    st.write("No alert was seen, but **the readings are not complete**: in the next 48 hours there is a "
                             f"gap of about {longest:.0f} hours. So an alert may have been missed.")
            else:
                st.write("There are no later readings.")

    if pd.notna(r["chance"]):
        st.subheader("Why this chance?")
        push = pushes(ebm, table.loc[[station]])[0] - usual_push()
        why = pd.DataFrame({"feature": [f"{NAMES[f]} = {r[f]:.2f}" for f in FEATURES], "push": push})
        why["effect"] = np.where(why["push"] > 0, "Raises the chance", "Lowers the chance")
        st.altair_chart(alt.Chart(why).mark_bar().encode(
            x=alt.X("push:Q", title="Push on the score, compared with a usual rising river",
                    axis=alt.Axis(tickCount=6)),
            y=alt.Y("feature:N", title=None, sort=alt.EncodingSortField("push", order="descending"),
                    axis=alt.Axis(labelLimit=320, labelOverlap=False)),
            color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Raises the chance", "Lowers the chance"], range=[ORANGE, BLUE])),
            tooltip=["feature", alt.Tooltip("push:Q", format="+.2f")]).properties(height=330), width="stretch")
        st.caption("The model adds these pushes together, so this is exactly how it made the chance.")

        st.subheader("What if?")
        st.write("Change a value and see the new chance. Everything else stays the same.")
        what = table.loc[[station], FEATURES].copy()
        x, y, z = st.columns(3)
        key = f"{station} {r['time']}"
        what["gap_to_alert"] = x.slider(NAMES["gap_to_alert"], 0.1, max(6.0, float(r["gap_to_alert"])),
                                        float(r["gap_to_alert"]), 0.05, key="gap " + key)
        what["basin_rain_12h"] = y.slider(NAMES["basin_rain_12h"], 0.0, max(150.0, float(r["basin_rain_12h"])),
                                          float(r["basin_rain_12h"]), 1.0, key="rain " + key)
        what["rise_1h"] = z.slider(NAMES["rise_1h"], min(-1.0, float(r["rise_1h"])), max(3.0, float(r["rise_1h"])),
                                   float(r["rise_1h"]), 0.05, key="rise " + key)
        new = float(one_chance(ebm, what)[0])
        st.metric("New chance of alert in 12 h", f"{new:.0%}", f"{(new - r['chance']) * 100:+.0f} points",
                  delta_color="inverse")
        st.write("**Warning**" if new >= line else "**No warning**")
    elif r["status"] == "Not rising fast":
        st.info("This river rose less than 0.2 m in the last 3 hours, so the model gives no chance.")

with tab_model:
    st.write("**Explainable Boosting Machine (EBM).** It learns one graph for each feature and adds them up, "
             "so every chance can be checked. A **Random Survival Forest** gives the rough hours left.")
    st.write("**Scores on months the models never trained on** (PR-AUC, higher is better; guessing gives 0.060)")
    st.dataframe(pd.read_csv("model/model_results.csv")[["Model", "PR-AUC", "Recall", "Precision", "MCC"]],
                 hide_index=True, width="stretch")
    st.write("EBM does not have the best score. It was chosen because people must be able to check a flood warning.")
    st.image("graphs/12_feature_curves.png", caption="The EBM's six strongest graphs. Above 1 = more likely than usual.")
    st.write("**Limits:** less than one year of data, many false warnings, and the first warning usually comes "
             "only about 2 hours before the alert. It uses river readings only, not weather forecasts.")
    st.caption("River data: Irrigation Department of Sri Lanka. Older readings collected by hhumal (GitHub, MIT License).")
