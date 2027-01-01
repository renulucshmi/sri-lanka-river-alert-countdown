"""Sri Lanka river alert countdown: the app.   Run it with:  streamlit run app.py"""
import html
import pickle
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, "src")      # shared code is in src
from river_live import download, features, latest
from river_model import FEATURES, hours_if_alert, one_chance, pushes

# the ten inputs of the model in plain words, with the unit
INPUTS = {"gap_to_alert": ("Distance to alert level", "m"),
          "basin_rain_12h": ("Rain along the river, 12 h", "mm"),
          "rise_1h": ("Rise in the last hour", "m"), "rise_3h": ("Rise in 3 hours", "m"),
          "rise_6h": ("Rise in 6 hours", "m"), "rise_12h": ("Rise in 12 hours", "m"),
          "rain_3h": ("Rain at the station, 3 h", "mm"), "rain_12h": ("Rain at the station, 12 h", "mm"),
          "rain_24h": ("Rain at the station, 24 h", "mm"), "rain_72h": ("Rain at the station, 72 h", "mm")}
# simple choices for "My own values": each one stands for a range of real training rows
RISE = {"Slowly": (0.2, 0.4), "Fast": (0.4, 1.0), "Very fast": (1.0, 99)}            # rise in 3 hours, m
RAIN = {"None": (0, 1), "Light": (1, 15), "Heavy": (15, 50), "Very heavy": (50, 999)}   # river rain in 12 hours, mm
NAVY, ORANGE = "#1B3A6B", "#C44E00"
STATUS = ["On alert", "Warning", "Rising, no warning", "Not rising fast", "No recent reading"]
CELL_COLOUR = {"On alert": "background-color: #FFD9D9; color: #8C1010", "Warning": "background-color: #FFF0C2; color: #6B4700"}
SHOWN = 5      # how many reasons to show
LIVE, OWN = "Rivers now", "Describe a river"
STORMS = {"Past alert": ("Putupaula", "2026-10-26 17:00"),            # an alert that the model caught
          "Past false warning": ("Thaldena", "2026-12-30 03:00")}
MEANING = ["Newest readings", "Putupaula, 26 October 2026", "Thaldena, 30 December 2026", "Answer three questions"]

st.set_page_config(page_title="River alert countdown", page_icon=":material/water:", layout="wide")
# the look of the page; the main colours are in .streamlit/config.toml
st.html("""<style>
.block-container {padding: 3.9rem 3rem 2rem; max-width: 1500px}
.st-key-panel {background: #EEF2F8; border-radius: 14px; padding: 1.2rem 1.3rem}
.st-key-panel [data-testid="stSelectbox"] div[role="group"], .st-key-panel [data-baseweb="select"] > div {background: white}
h1 {font-size: 2rem !important; padding: 0 !important}
.st-key-top {border-bottom: 3px solid #1B3A6B; padding-bottom: .6rem}
.st-key-top [data-testid="stHeadingWithActionElements"] {margin: 0}
h3 {font-size: 1.25rem !important}
[data-testid="stMetric"] {border: 1px solid #D3DCEA; border-radius: 12px; padding: .7rem 1rem}
[data-testid="stMetricValue"] {font-size: 1.5rem}
[data-testid="stCaptionContainer"] {opacity: 1}
[data-testid="stCaptionContainer"] p {color: #46566E; opacity: 1}
@media (max-width: 600px) {
  .block-container {padding: 4.6rem 1rem 2rem}          /* three number boxes fit side by side on a phone */
  [data-testid="stMetric"] {padding: .5rem .55rem}
  [data-testid="stMetricValue"] {font-size: 1.15rem}
  [data-testid="stMetricLabel"] p {font-size: .78rem}
}
</style>""")


# ---------- load once and remember ----------
@st.cache_resource
def load_model():
    with open("model/river_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def training_rows():
    data = pd.read_csv("data/processed/river_features.csv")
    return data.loc[data["split"] == "train", FEATURES]

@st.cache_data
def typical(column, low, high, inputs):
    """The middle value of each input, over the training rows where the column is in this range."""
    rows = training_rows()
    return rows.loc[(rows[column] >= low) & (rows[column] < high), inputs].median().to_dict()

@st.cache_data
def usual_push():
    """The average training row: every push is measured from here."""
    return pushes(load_model()["ebm"], training_rows()).mean(axis=0)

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
live, problem = live_readings()


# ---------- what happens when something is clicked ----------
state = st.session_state

def change_choice():
    """An example opens its own river. Live now opens the river with the highest risk."""
    state.river = STORMS.get(state.choice, (None,))[0]

if "river" not in state:                      # first visit
    state.choice = LIVE if problem is None else list(STORMS)[0]
    state.metres, state.rise, state.rain = 1.0, "Fast", "Heavy"
    change_choice()
for k in ["choice", "river", "metres", "rise", "rain"]:
    state[k] = state[k]                       # keep the choices when the other page is open


# ---------- small helpers ----------
def room(gap):
    """How far the river is from its alert level."""
    return f"{gap:.2f} m below" if gap > 0 else f"{-gap:.2f} m above" if gap < -0.005 else "at"

BOX_COLOURS = {"alert": ("#FFE3E3", "#C62828", "#7A1010"), "warning": ("#FFF4D6", "#D98E04", "#5C3B00"),
               "calm": ("#EEF2F8", "#1B3A6B", "#14233D")}      # background, left edge, text

def big_box(kind, number, title, text):
    """The main answer: one big number with a short explanation."""
    back, edge, ink = BOX_COLOURS[kind]
    st.html(f"""<div style="background:{back}; border-left:8px solid {edge}; border-radius:12px; padding:1rem 1.2rem;
                            color:{ink}; display:flex; gap:1.3rem; align-items:center">
        <div style="font-size:clamp(2.2rem, 8vw, 3rem); font-weight:700; line-height:1; white-space:nowrap">{number}</div>
        <div><div style="font-size:1.15rem; font-weight:700">{title}</div>{html.escape(text)}</div></div>""")

def answer(chance, text):
    warn = chance >= line
    big_box("warning" if warn else "calm", f"{chance:.0%}", "Warning" if warn else "No warning",
            f"Chance of an alert in the next 12 hours. {text}")

def why(row, height=210):
    """Show the strongest reasons for the chance. row holds the ten inputs."""
    st.subheader("Why this answer?")
    push = pushes(ebm, pd.DataFrame([row])[FEATURES])[0] - usual_push()
    d = pd.DataFrame({"reason": [f"{INPUTS[f][0]}: {row[f]:.{2 if INPUTS[f][1] == 'm' else 0}f} {INPUTS[f][1]}"
                                 for f in FEATURES], "push": push})
    d["effect"] = np.where(d["push"] > 0, "Raises the chance", "Lowers the chance")
    d = d.loc[d["push"].abs().nlargest(SHOWN).index]
    st.altair_chart(alt.Chart(d).mark_bar(size=height // 11, cornerRadiusEnd=4).encode(
        x=alt.X("push:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
        y=alt.Y("reason:N", title=None, sort=alt.EncodingSortField("push", order="descending"),
                axis=alt.Axis(labelLimit=260, labelFontSize=14, labelOverlap=False, ticks=False, domain=False)),
        color=alt.Color("effect:N", legend=None,
                        scale=alt.Scale(domain=["Raises the chance", "Lowers the chance"], range=[ORANGE, NAVY])),
        tooltip=["reason", "effect", alt.Tooltip("push:Q", format="+.2f", title="Effect on the score")]
    ).properties(height=height), width="stretch")
    st.caption(f"Orange raises the chance and navy lowers it, compared with a usual rising river. "
               f"These are the {SHOWN} strongest of the 10 inputs.")


# ---------- top of both pages ----------
top = st.container(key="top", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
top.title("River alert countdown", width="content")
page = top.segmented_control("Page", ["Predict", "About"], key="page", default="Predict", required=True,
                              label_visibility="collapsed")
st.write("Find out if a rising Sri Lankan river may reach its alert level in the next 12 hours. "
         "The alert level is the first danger level of a river, before a minor flood.")


# ---------- about page ----------
if page == "About":
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.write("The main model is an **Explainable Boosting Machine (EBM)**. It learns one graph for each input and adds them up, "
                 "so every answer can be checked. These scores come from test months that were not used for training.")
        a, b, c = st.columns(3)
        a.metric("Alerts warned", "86 of 128", help="Counting every alert in the test months.")
        b.metric("ROC-AUC", "0.860", help="How well it ranks risky hours above safe ones. 0.5 is guessing and 1 is perfect.")
        c.metric("PR-AUC", "0.408", help="A stricter score for rare events. Guessing gives 0.060.")
        st.subheader("Limits")
        st.markdown("""
- About 3 in 4 hourly warnings are false. The warning line is low because missing a flood is worse.
- It gives no answer for a river that rises less than 0.2 m in 3 hours.
- The first warning usually comes only about 2 hours before the alert.
- It learned from less than one year of data, and it does not use weather forecasts.
- It is a student project, not an official flood warning. In danger, call the Disaster Management Centre on 117.
""")
        st.caption("River data: Irrigation Department of Sri Lanka. Older readings collected by hhumal (GitHub, MIT License).")
    with right:
        st.subheader("What the model learned")
        st.image("graphs/12_feature_curves.png")
        st.caption("The six strongest inputs. Above 1 means an alert is more likely than usual.")
        st.subheader("Compared with other models")
        scores = pd.read_csv("model/model_results.csv")[["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision"]]
        st.dataframe(scores.style.format("{:.3f}", subset=scores.columns[1:]), hide_index=True, width="stretch")
        st.write("EBM does not have the best score. It was chosen because people must be able to check a flood warning.")
    st.stop()


# ---------- predict page ----------
# inputs in the pale box on the left, the answer and graphs on the right
left, right = st.columns([1, 2], gap="large")
panel = left.container(key="panel")
choice = panel.radio("**What do you want to see?**", [LIVE, *STORMS, OWN], key="choice", on_change=change_choice,
                     captions=MEANING)

if choice == OWN:
    with panel:
        metres = st.slider("1. How far is the water below the alert level?", 0.1, 6.0, step=0.1, format="%.1f m", key="metres")
        rise = st.segmented_control("2. How fast is the water rising?", list(RISE), key="rise", required=True)
        rise_values = typical("rise_3h", *RISE[rise], ["rise_1h", "rise_3h", "rise_6h", "rise_12h"])
        st.caption(f"{rise}: the water rose about {rise_values['rise_3h']:.1f} m in the last 3 hours.")
        rain = st.segmented_control("3. How much rain fell along the river in the last 12 hours?", list(RAIN), key="rain", required=True)
        rain_values = typical("basin_rain_12h", *RAIN[rain], ["basin_rain_12h", "rain_3h", "rain_12h", "rain_24h", "rain_72h"])
        st.caption("None: almost no rain." if rain == "None" else f"{rain}: about {rain_values['basin_rain_12h']:.0f} mm of rain.")
        values = {"gap_to_alert": metres, **rise_values, **rain_values}      # all ten inputs of the model
    with right:
        answer(float(one_chance(ebm, pd.DataFrame([values]))[0]), f"The river is {room(metres)} its alert level.")
        why(values, height=340)
    st.stop()

if choice == LIVE:
    if problem:
        st.error("Could not get live readings. Choose a past storm, or describe a river.")
        st.stop()
    readings = live
    now = pd.Timestamp.now(tz="Asia/Colombo").tz_localize(None)
else:
    everything = old_readings()
    time = everything["Observation_Time"]
    now = pd.Timestamp(STORMS[choice][1])
    readings = everything[(time > now - pd.Timedelta(days=6)) & (time <= now)]
if readings.empty:
    st.error("There are no readings for this time.")
    st.stop()

# the chance for every river
table = latest(features(readings), now)
table["chance"] = np.nan
full = table[FEATURES].notna().all(axis=1)
use = full & (table["gap_to_alert"] > 0) & (table["rise_3h"] >= 0.2)      # the model learned only from these moments
if use.any():
    table.loc[use, "chance"] = one_chance(ebm, table[use])
table["status"] = np.select(
    [table["gap_to_alert"] <= 0, table["chance"] >= line, use, full],
    ["On alert", "Warning", "Rising, no warning", "Not rising fast"], "No recent reading")
silent = sorted(set(readings["gauge"]) - set(table.index))
rivers = pd.concat([table, pd.DataFrame({"status": "No recent reading"}, index=silent)])
rivers["status"] = pd.Categorical(rivers["status"], STATUS, ordered=True)
rivers = rivers.sort_values(["status", "chance"], ascending=[True, False])      # highest risk first
count = rivers["status"].value_counts()

def river_label(name):
    chance = rivers.loc[name, "chance"]
    return f"{name} ({rivers.loc[name, 'status'].lower()}" + (f", {chance:.0%})" if pd.notna(chance) else ")")

names = list(rivers.index)
if state.river not in names:
    state.river = names[0]
state.river = state.river                     # keep the chosen river
station = panel.selectbox("River station", names, key="river", format_func=river_label)
r = rivers.loc[station]
panel.caption(f"{now:%d %b %Y, %H:%M}. Of {len(rivers)} stations, {count['On alert']} are on alert and {count['Warning']} have a warning.")

# the answer
with right:
    if r["status"] == "On alert":
        big_box("alert", f"{-r['gap_to_alert']:.2f} m", "On alert now", f"{station} is this far above its alert level.")
    elif pd.notna(r["chance"]):
        answer(r["chance"], f"{station} is {room(r['gap_to_alert'])} its alert level.")
    elif r["status"] == "Not rising fast":
        big_box("calm", f"{r['gap_to_alert']:.2f} m", "Not rising fast", f"{station} is this far below its alert level. "
                "The model gives a chance only when a river rises at least 0.2 m in 3 hours.")
    else:
        big_box("calm", "–", "No recent reading", f"{station} does not have enough readings from the last few hours.")
    if pd.notna(r["rise_1h"]) and abs(r["rise_1h"]) > 1:
        st.info("The level changed by more than 1 m in one hour. It may be real, or a typing mistake in the reading.")
with right:
    level_place, why_place = st.columns(2, gap="large")
# the level in the last 3 days
past = readings[(readings["gauge"] == station) & (readings["Observation_Time"] > now - pd.Timedelta(days=3))]
with level_place:
    if len(past):
        level = alt.Chart(past).mark_line(color=NAVY, point=alt.OverlayMarkDef(size=12, color=NAVY)).encode(
            x=alt.X("Observation_Time:T", title=None, axis=alt.Axis(format="%d %b", tickCount="day", labelFontSize=14, grid=False)),
            y=alt.Y("water_level:Q", title="Water level (m)", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5, labelFontSize=14, titleFontSize=14)),
            tooltip=[alt.Tooltip("Observation_Time:T", format="%d %b %H:%M", title="Time"),
                     alt.Tooltip("water_level:Q", format=".2f", title="Level (m)")])
        limit = pd.DataFrame({"y": [past["alertpull"].iloc[-1]], "text": ["Alert level"]})
        rule = alt.Chart(limit).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(y="y:Q")
        text = alt.Chart(limit).mark_text(color=ORANGE, align="left", dx=5, dy=-8, fontSize=14).encode(
            x=alt.value(0), y="y:Q", text="text:N")
        st.subheader("Water level, last 3 days")
        st.altair_chart((level + rule + text).properties(height=260), width="stretch")

with right:
    if choice in STORMS and pd.notna(r["gap_to_alert"]):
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

with why_place:
    if pd.notna(r["chance"]):
        why(r, height=260)
        hours = float(hours_if_alert(forest, rivers.loc[[station], FEATURES].astype(float))[0])
        st.caption(f"**If** an alert comes within 48 hours, a rough guess is in about {hours:.0f} hours. "
                   "In testing this guess was wrong by about 10 hours on average.")

with right:
    with st.expander("See all rivers"):
        show = rivers.rename_axis("Station").reset_index()
        show["river_chance"] = [f"{c:.0%}" if pd.notna(c) else "–" for c in show["chance"]]
        show["room"] = [room(g) if pd.notna(g) else "–" for g in show["gap_to_alert"]]
        show["status"] = show["status"].astype(str)
        st.dataframe(show[["Station", "status", "river_chance", "room"]].style.map(lambda s: CELL_COLOUR.get(s, ""), subset=["status"]),
                     hide_index=True, width="stretch", height=420,
                     column_config={"status": "Status", "river_chance": "Chance in 12 h", "room": "From alert level"})
