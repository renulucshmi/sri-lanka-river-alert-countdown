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

# the ten inputs of the model: name, unit, lowest and highest value of the slider, step
INPUTS = {"gap_to_alert": ("Metres left before alert", "m", 0.01, 7.0, 0.01),
          "basin_rain_12h": ("River basin rain, 12 h", "mm", 0.0, 200.0, 1.0),
          "rise_1h": ("Rise in 1 h", "m", -1.0, 3.0, 0.01),
          "rise_3h": ("Rise in 3 h", "m", 0.2, 4.5, 0.01),
          "rise_6h": ("Rise in 6 h", "m", -2.0, 5.5, 0.01),
          "rise_12h": ("Rise in 12 h", "m", -2.0, 6.0, 0.01),
          "rain_3h": ("Station rain, 3 h", "mm", 0.0, 220.0, 1.0),
          "rain_12h": ("Station rain, 12 h", "mm", 0.0, 350.0, 1.0),
          "rain_24h": ("Station rain, 24 h", "mm", 0.0, 350.0, 1.0),
          "rain_72h": ("Station rain, 72 h", "mm", 0.0, 400.0, 1.0)}
MAIN_INPUTS = ["gap_to_alert", "basin_rain_12h", "rise_1h", "rise_3h"]
NAVY, ORANGE = "#1B3A6B", "#C44E00"
STATUS = ["On alert", "Warning", "Rising, no warning", "Not rising fast", "No recent reading"]
CELL_COLOUR = {"On alert": "background-color: #FFD9D9; color: #8C1010", "Warning": "background-color: #FFF0C2; color: #6B4700"}
PAGES = ["All rivers", "One river", "Try it", "About"]
SHOWN = 5      # how many reasons to show
EXAMPLES = {"Caught alert: Putupaula": ("Putupaula", "2026-10-26 17:00"),
            "False warning: Thaldena": ("Thaldena", "2026-12-30 03:00"),
            "Choose my own time": (None, "2026-11-28 12:00")}

st.set_page_config(page_title="River alert countdown", page_icon=":material/water:")
# the look of the page; the main colours are in .streamlit/config.toml
st.html("""<style>
.block-container {padding-top: 3rem}
h1 {font-size: 2rem !important; border-bottom: 3px solid #1B3A6B; padding-bottom: .6rem !important; margin-bottom: .7rem !important}
h3 {font-size: 1.25rem !important}
[data-testid="stMetric"] {border: 1px solid #D3DCEA; border-radius: 12px; padding: .7rem 1rem}
[data-testid="stMetricValue"] {font-size: 1.5rem}
[data-testid="stCaptionContainer"] {opacity: 1}
[data-testid="stCaptionContainer"] p {color: #46566E; opacity: 1}
div:has(> .st-key-answer) {position: sticky; top: 3.5rem; z-index: 5; background: white}
@media (max-width: 600px) {          /* three number boxes fit side by side on a phone */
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


# ---------- what happens when a button, example or table row is clicked ----------
state = st.session_state

def open_river(station):
    state.river, state.page = station, "One river"

def change_time():
    """A ready example opens its river at once. The other choices open the list of rivers."""
    station = EXAMPLES[state.get("example", list(EXAMPLES)[0])][0] if state.mode == "Replay a past day" else None
    if station:
        open_river(station)
    else:
        state.page = "All rivers"

def click_table():
    cells = state.rivers_table.selection.cells
    if cells:
        open_river(state.table_order[cells[0][0]])

def start_from(name, values):
    """Put these ten values on the sliders of the page 'Try it'."""
    for f in FEATURES:
        low, high = INPUTS[f][2:4]
        state["try " + f] = float(np.clip(values[f], low, high))
    state.start_name = name
    state.start_chance = float(one_chance(ebm, pd.DataFrame([{f: state["try " + f] for f in FEATURES}]))[0])
    state.page = "Try it"

if "river" not in state:                      # first visit
    start_from("Usual rising river", training_rows().median())
    state.mode = "Live now" if problem is None else "Replay a past day"
    state.river = None
    change_time()
for k in ["mode", "example", "day", "hour"] + ["try " + f for f in FEATURES]:
    if k in state:
        state[k] = state[k]                   # keep the choices when another page is open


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

def why(row):
    """Show the strongest reasons for the chance. row holds the ten inputs."""
    st.subheader("Why this answer?")
    push = pushes(ebm, pd.DataFrame([row])[FEATURES])[0] - usual_push()
    d = pd.DataFrame({"reason": [f"{INPUTS[f][0]}: {row[f]:.{2 if INPUTS[f][1] == 'm' else 0}f} {INPUTS[f][1]}"
                                 for f in FEATURES], "push": push})
    d["effect"] = np.where(d["push"] > 0, "Raises the chance", "Lowers the chance")
    d = d.loc[d["push"].abs().nlargest(SHOWN).index]
    st.altair_chart(alt.Chart(d).mark_bar(size=20, cornerRadiusEnd=4).encode(
        x=alt.X("push:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
        y=alt.Y("reason:N", title=None, sort=alt.EncodingSortField("push", order="descending"),
                axis=alt.Axis(labelLimit=260, labelFontSize=14, labelOverlap=False, ticks=False, domain=False)),
        color=alt.Color("effect:N", legend=None,
                        scale=alt.Scale(domain=["Raises the chance", "Lowers the chance"], range=[ORANGE, NAVY])),
        tooltip=["reason", "effect", alt.Tooltip("push:Q", format="+.2f", title="Effect on the score")]
    ).properties(height=210), width="stretch")
    st.caption(f"Orange raises the chance and navy lowers it, compared with a usual rising river. "
               f"These are the {SHOWN} strongest of the 10 inputs.")


# ---------- top of every page ----------
st.title("River alert countdown")
st.write("Find out if a rising Sri Lankan river may reach its alert level in the next 12 hours.")
page = st.segmented_control("Page", PAGES, key="page", required=True, label_visibility="collapsed")


# ---------- pages that do not need river readings ----------
if page == "Try it":
    usual = training_rows().median()
    storms = {"Putupaula storm": ("Putupaula", "2026-10-26 17:00:00"), "Thaldena storm": ("Thaldena", "2026-12-30 03:00:00")}
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("Try an example:", width="content")
        st.button("Usual rising river", on_click=start_from, args=("Usual rising river", usual))
        for name, (station, time) in storms.items():
            rows = pd.read_csv("data/processed/river_features.csv")
            row = rows[(rows["station"] == station) & (rows["time"] == time)].iloc[0]
            st.button(name, on_click=start_from, args=(name, row))
    box = st.container(key="answer")          # the answer goes here, above the sliders, and stays visible

    def slider(f, place):
        name, unit, low, high, step = INPUTS[f]
        return place.slider(f"{name} ({unit})", low, high, step=step, key="try " + f,
                            format="%.0f" if unit == "mm" else "%.2f")

    values = {f: slider(f, place) for f, place in zip(MAIN_INPUTS, [*st.columns(2), *st.columns(2)])}
    with st.expander("More values"):
        others = [f for f in INPUTS if f not in MAIN_INPUTS]
        values |= {f: slider(f, place) for f, place in zip(others, [*st.columns(2), *st.columns(2), *st.columns(2)])}
    rains = ["rain_3h", "rain_12h", "rain_24h", "rain_72h"]
    fixed = np.maximum.accumulate([values[f] for f in rains])      # 24 hours cannot have less rain than 12 hours
    if any(a != values[f] for a, f in zip(fixed, rains)):
        st.caption("A longer time cannot have less rain than a shorter one, so the app raised the longer rain values.")
    values |= dict(zip(rains, map(float, fixed)))
    chance = float(one_chance(ebm, pd.DataFrame([values]))[0])
    change = round(chance * 100) - round(state.start_chance * 100)
    with box:
        answer(chance, f"Before your changes it was {state.start_chance:.0%} ({state.start_name})." if change
               else f"Values from: {state.start_name}. Move a slider to change them.")
    why(values)
    st.stop()

if page == "About":
    st.write("The main model is an **Explainable Boosting Machine (EBM)**. It learns one graph for each input and adds them up, "
             "so every answer can be checked. These scores come from test months that were not used for training.")
    a, b, c = st.columns(3)
    a.metric("Alerts warned about", "86 of 128", help="Counting every alert in the test months.")
    b.metric("ROC-AUC", "0.860", help="How well it ranks risky hours above safe ones. 0.5 is guessing and 1 is perfect.")
    c.metric("PR-AUC", "0.408", help="A stricter score for rare events. Guessing gives 0.060.")
    st.subheader("What the model learned")
    st.image("graphs/12_feature_curves.png")
    st.caption("The six strongest inputs. Above 1 means an alert is more likely than usual.")
    st.subheader("Compared with other models")
    scores = pd.read_csv("model/model_results.csv")[["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision"]]
    st.dataframe(scores.style.format("{:.3f}", subset=scores.columns[1:]), hide_index=True, width="stretch")
    st.write("EBM does not have the best score. It was chosen because people must be able to check a flood warning.")
    st.subheader("Limits")
    st.markdown("""
- About 3 in 4 hourly warnings are false. The warning line is low because missing a flood is worse.
- It gives no answer for a river that rises less than 0.2 m in 3 hours.
- The first warning usually comes only about 2 hours before the alert.
- It learned from less than one year of data, and it does not use weather forecasts.
- It is a student project, not an official flood warning. In danger, call the Disaster Management Centre on 117.
""")
    st.caption("River data: Irrigation Department of Sri Lanka. Older readings collected by hhumal (GitHub, MIT License).")
    st.stop()


# ---------- which time do we look at? ----------
left, right = st.columns(2, vertical_alignment="bottom")
station_place = right                         # the river list goes next to the other choices
mode = left.segmented_control("Readings", ["Live now", "Replay a past day"], key="mode", required=True, on_change=change_time)
if mode == "Live now":
    if problem:
        st.error("Could not get live readings. Choose **Replay a past day**, or open **Try it**.")
        st.caption(f"Reason: {problem}")
        st.stop()
    readings = live
    now = pd.Timestamp.now(tz="Asia/Colombo").tz_localize(None)
else:
    everything = old_readings()
    time = everything["Observation_Time"]
    left, station_place = st.columns(2)
    example = left.selectbox("Example", list(EXAMPLES), key="example", on_change=change_time)
    now = pd.Timestamp(EXAMPLES[example][1])
    if example == "Choose my own time":
        state.setdefault("day", now.date())
        state.setdefault("hour", now.hour)
        left, right = st.columns(2)
        day = left.date_input("Day", min_value=pd.Timestamp("2026-10-16"), max_value=time.max(), key="day")
        now = pd.Timestamp(day) + pd.Timedelta(hours=right.slider("Hour", 0, 23, key="hour"))
    if problem:
        st.caption("Live readings are not available right now, so the app shows a past day.")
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
everyone["status"] = pd.Categorical(everyone["status"], STATUS, ordered=True)
everyone = everyone.sort_values(["status", "chance"], ascending=[True, False])
count = everyone["status"].value_counts()


# ---------- all rivers ----------
if page == "All rivers":
    alerts, warnings = count["On alert"], count["Warning"]
    st.subheader(f"{alerts} on alert, {warnings} with a warning" if alerts + warnings else "No river is on alert or has a warning")
    st.write(f"{len(everyone)} stations, {now:%d %b %Y, %H:%M}. Click a river to open it.")
    show = everyone.rename_axis("Station").reset_index()
    show["river_chance"] = [f"{c:.0%}" if pd.notna(c) else "–" for c in show["chance"]]
    show["room"] = [room(g) if pd.notna(g) else "–" for g in show["gap_to_alert"]]
    show["status"] = show["status"].astype(str)
    state.table_order = list(show["Station"])
    st.dataframe(
        show[["Station", "status", "river_chance", "room"]].style.map(lambda s: CELL_COLOUR.get(s, ""), subset=["status"]),
        hide_index=True, width="stretch", height=480, row_height=40, key="rivers_table",
        on_select=click_table, selection_mode="single-cell",
        column_config={"status": "Status", "river_chance": "Chance in 12 h", "room": "From alert level"})
    st.caption("The model gives a chance only when a river rises at least 0.2 m in 3 hours. "
               f"A warning means {line:.0%} or more. In testing, about 3 in 4 hourly warnings were false.")
    st.stop()


# ---------- one river ----------
names = list(everyone.index)
if state.river not in names:
    state.river = names[0]
state.station = state.river
station = station_place.selectbox("River station", names, key="station", on_change=lambda: state.update(river=state.station))
r = everyone.loc[station]

if r["status"] == "On alert":
    big_box("alert", f"{-r['gap_to_alert']:.2f} m", "On alert now", f"{station} is this far above its alert level.")
elif pd.notna(r["chance"]):
    answer(r["chance"], f"{station} is {room(r['gap_to_alert'])} its alert level.")
elif r["status"] == "Not rising fast":
    with st.container(border=True):
        st.markdown(f"**Not rising fast, so there is no chance to show.** {station} is {room(r['gap_to_alert'])} its alert level.")
else:
    with st.container(border=True):
        st.markdown(f"**No recent reading.** {station} does not have enough readings from the last few hours.")

if pd.notna(r["level"]):
    with st.container(horizontal=True, gap="small"):
        st.metric("Level now", f"{r['level']:.2f} m", width="content")
        st.metric("Alert level", f"{r['alert_level']:.2f} m", width="content")
        if pd.notna(r["rise_3h"]):
            st.metric("Rise in 3 hours", f"{r['rise_3h']:+.2f} m", width="content")
if pd.notna(r["rise_1h"]) and abs(r["rise_1h"]) > 1:
    st.info("The level changed by more than 1 m in one hour. It may be real, or a typing mistake in the reading.")
if pd.notna(r["chance"]):
    st.button("Try other values", type="primary", on_click=start_from, args=(f"{station}, {now:%d %b %H:%M}", r))

# the level in the last 3 days
past = readings[(readings["gauge"] == station) & (readings["Observation_Time"] > now - pd.Timedelta(days=3))]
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

if mode == "Replay a past day" and pd.notna(r["gap_to_alert"]):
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
    why(r)
    st.caption(f"If an alert comes, a rough guess is in about {r['hours_left']:.0f} hours. In testing this guess was wrong by about 10 hours on average.")
