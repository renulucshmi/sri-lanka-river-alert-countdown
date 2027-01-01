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
BLUE, ORANGE = "#1F5FA8", "#C44E00"
STATUS = {"On alert": "red", "Warning": "orange", "Rising, no warning": "blue",
          "Not rising fast": "gray", "No recent reading": "gray"}
CELL_COLOUR = {"On alert": "background-color: #FFD9D9; color: #8C1010", "Warning": "background-color: #FFE8CC; color: #7A3300",
               "Rising, no warning": "background-color: #DCEBFB; color: #174A80"}
PAGES = ["All rivers", "One river", "Try it yourself", "About"]
EXAMPLES = {"Caught alert: Putupaula": ("Putupaula", "2026-10-26 17:00"),
            "False warning: Thaldena": ("Thaldena", "2026-12-30 03:00"),
            "Choose my own time": (None, "2026-11-28 12:00")}

st.set_page_config(page_title="River alert countdown", page_icon="🌊", layout="wide")
# less empty space at the top, and numbers that fit side by side on a phone
st.html("<style>.block-container {padding-top: 2.5rem} [data-testid='stMetricValue'] {font-size: 1.5rem}</style>")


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
    """Put these ten values on the sliders of the page 'Try it yourself'."""
    for f in FEATURES:
        low, high = INPUTS[f][2:4]
        state["try " + f] = float(np.clip(values[f], low, high))
    state.start_name = name
    state.start_chance = float(one_chance(ebm, pd.DataFrame([{f: state["try " + f] for f in FEATURES}]))[0])
    state.page = "Try it yourself"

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

def answer(chance, text):
    """The main answer in one coloured box."""
    if chance >= line:
        st.warning(f"**Warning: {chance:.0%} chance of an alert in the next 12 hours.** {text}", icon="⚠️")
    else:
        st.info(f"**No warning: {chance:.0%} chance of an alert in the next 12 hours.** {text}", icon="ℹ️")

def why(row):
    """Show what raised or lowered the chance. row holds the ten inputs."""
    st.subheader("What raised or lowered the chance?")
    push = pushes(ebm, pd.DataFrame([row])[FEATURES])[0] - usual_push()
    d = pd.DataFrame({"reason": [f"{INPUTS[f][0]}: {row[f]:.{2 if INPUTS[f][1] == 'm' else 0}f} {INPUTS[f][1]}"
                                 for f in FEATURES], "push": push})
    d["effect"] = np.where(d["push"] > 0, "Raises the chance", "Lowers the chance")
    top = d.loc[d["push"].abs().nlargest(2).index]
    st.write("Strongest effects: " + " and ".join(f"**{r.reason}** ({r.effect.split()[0].lower()} it)" for r in top.itertuples())
             + ".")
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        x=alt.X("push:Q", title="Effect on the score", axis=alt.Axis(tickCount=5)),
        y=alt.Y("reason:N", title=None, sort=alt.EncodingSortField("push", order="descending"),
                axis=alt.Axis(labelLimit=230, labelOverlap=False)),
        color=alt.Color("effect:N", legend=None,
                        scale=alt.Scale(domain=["Raises the chance", "Lowers the chance"], range=[ORANGE, BLUE])),
        tooltip=["reason", "effect", alt.Tooltip("push:Q", format="+.2f", title="Effect on the score")]
    ).properties(height=300), width="stretch")
    st.caption("Orange bars to the right raise the chance. Blue bars to the left lower it. Each bar is compared with a usual "
               "rising river. The model only adds these effects together, so this is exactly how it made the chance.")


# ---------- top of every page ----------
st.markdown("## 🌊 Sri Lanka river alert countdown")
st.markdown("Will a rising river reach its alert level in the next 12 hours?  \n"
            ":orange[**Student project, not an official flood warning.** In danger, follow the Disaster Management Centre "
            "(call **117**) and the Irrigation Department.]")
page = st.segmented_control("Page", PAGES, key="page", required=True, label_visibility="collapsed")


# ---------- pages that do not need river readings ----------
if page == "Try it yourself":
    st.markdown("Move a slider and see the new chance. This works even when all rivers are calm.")
    usual = training_rows().median()
    storms = {"Storm at Putupaula": ("Putupaula", "2026-10-26 17:00:00"), "Storm at Thaldena": ("Thaldena", "2026-12-30 03:00:00")}
    with st.container(horizontal=True):
        st.button("Usual rising river", on_click=start_from, args=("Usual rising river", usual))
        for name, (station, time) in storms.items():
            rows = pd.read_csv("data/processed/river_features.csv")
            row = rows[(rows["station"] == station) & (rows["time"] == time)].iloc[0]
            st.button(name, on_click=start_from, args=(name, row))
    box = st.container()                      # the answer goes here, above the sliders

    def slider(f, place):
        name, unit, low, high, step = INPUTS[f]
        return place.slider(f"{name} ({unit})", low, high, step=step, key="try " + f)

    values = {f: slider(f, place) for f, place in zip(MAIN_INPUTS, [*st.columns(2), *st.columns(2)])}
    with st.expander("More values"):
        others = [f for f in INPUTS if f not in MAIN_INPUTS]
        values |= {f: slider(f, place) for f, place in zip(others, [*st.columns(3), *st.columns(3)])}
    rains = ["rain_3h", "rain_12h", "rain_24h", "rain_72h"]
    fixed = np.maximum.accumulate([values[f] for f in rains])      # 24 hours cannot have less rain than 12 hours
    if any(a != values[f] for a, f in zip(fixed, rains)):
        st.caption("A longer time cannot have less rain than a shorter one, so the app raised the longer rain values.")
    values |= dict(zip(rains, map(float, fixed)))
    chance = float(one_chance(ebm, pd.DataFrame([values]))[0])
    change = round(chance * 100) - round(state.start_chance * 100)
    with box:
        answer(chance, f"The river is {room(values['gap_to_alert'])} its alert level. Started from: {state.start_name}"
                       + (f" ({state.start_chance:.0%}, now {change:+d} points)." if change else "."))
    why(values)
    st.stop()

if page == "About":
    st.write("**In short:** in the test months, the model warned before 86 of 128 alerts (67%). About 3 in 4 hourly warnings "
             "were false. The warning line is low on purpose, because missing a flood is worse than a false warning.")
    st.write("**Explainable Boosting Machine (EBM).** It learns one graph for each input and adds them up, "
             "so every chance can be checked. A **Random Survival Forest** gives the rough hours left.")
    st.image("graphs/12_feature_curves.png", caption="The EBM's six strongest graphs. Above 1 = more likely than usual.")
    st.write("**Scores on months the models never trained on** (PR-AUC, higher is better; guessing gives 0.060)")
    st.dataframe(pd.read_csv("model/model_results.csv")[["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "MCC"]],
                 hide_index=True, width="stretch")
    st.write("EBM does not have the best score. It was chosen because people must be able to check a flood warning.")
    st.write("**Limits:** less than one year of data, many false warnings, no warning for rivers that rise slowly, and the first "
             "warning usually comes only about 2 hours before the alert. It uses river readings only, not weather forecasts.")
    st.caption("River data: Irrigation Department of Sri Lanka. Older readings collected by hhumal (GitHub, MIT License).")
    st.stop()


# ---------- which time do we look at? ----------
left, middle, right = st.columns([2, 2, 2], vertical_alignment="bottom")
mode = left.segmented_control("Readings", ["Live now", "Replay a past day"], key="mode", required=True, on_change=change_time)
if mode == "Live now":
    if middle.button("Refresh"):
        live_readings.clear()
        st.rerun()
    if problem:
        st.error("Could not get live readings. Choose **Replay a past day**, or open **Try it yourself**.")
        st.caption(f"Reason: {problem}")
        st.stop()
    readings = live
    now = pd.Timestamp.now(tz="Asia/Colombo").tz_localize(None)
else:
    everything = old_readings()
    time = everything["Observation_Time"]
    example = middle.selectbox("Example", list(EXAMPLES), key="example", on_change=change_time)
    now = pd.Timestamp(EXAMPLES[example][1])
    if example == "Choose my own time":
        state.setdefault("day", now.date())
        state.setdefault("hour", now.hour)
        day = right.date_input("Day", min_value=pd.Timestamp("2026-10-16"), max_value=time.max(), key="day")
        now = pd.Timestamp(day) + pd.Timedelta(hours=st.slider("Hour", 0, 23, key="hour"))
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
everyone["status"] = pd.Categorical(everyone["status"], list(STATUS), ordered=True)
everyone = everyone.sort_values(["status", "chance"], ascending=[True, False])
count = everyone["status"].value_counts()


# ---------- all rivers ----------
if page == "All rivers":
    st.markdown(f"**{now:%d %b %Y, %H:%M}** &nbsp; " + " ".join(f":{c}-badge[{s}: {count[s]}]" for s, c in STATUS.items()))
    st.markdown("**Click a river to see its details.**")
    show = everyone.rename_axis("Station").reset_index()
    show["river_chance"] = [f"{c:.0%}" if pd.notna(c) else "Already on alert" if s == "On alert" else "Not scored"
                            for c, s in zip(show["chance"], show["status"])]
    show["room"] = [room(g) if pd.notna(g) else "–" for g in show["gap_to_alert"]]
    show["last_reading"] = show["Station"].map(readings.groupby("gauge")["Observation_Time"].max())
    show["status"] = show["status"].astype(str)
    state.table_order = list(show["Station"])
    columns = ["Station", "status", "river_chance", "room", "rise_3h", "level", "last_reading", "basin"]
    st.dataframe(
        show[columns].style.map(lambda s: CELL_COLOUR.get(s, ""), subset=["status"]),
        hide_index=True, width="stretch", height=460, key="rivers_table", on_select=click_table, selection_mode="single-cell",
        column_config={"status": "Status", "river_chance": "Chance in 12 h", "room": "Compared with alert level",
                       "rise_3h": st.column_config.NumberColumn("Rise in 3 h (m)", format="%.2f"),
                       "level": st.column_config.NumberColumn("Level (m)", format="%.2f"),
                       "last_reading": st.column_config.DatetimeColumn("Last reading", format="D MMM, HH:mm"),
                       "basin": "River"})
    st.caption(f"**Warning** means the chance is {line:.0%} or more. This line is low on purpose, because missing a flood is worse "
               "than a false warning. In testing, about 3 in 4 hourly warnings were false.  \n"
               "**Not scored** means the river rose less than 0.2 m in 3 hours, or it has no recent reading. "
               "The model learned only from rising rivers.")
    st.stop()


# ---------- one river ----------
names = list(everyone.index)
if state.river not in names:
    state.river = names[0]
state.station = state.river
station = st.selectbox("River station", names, key="station", on_change=lambda: state.update(river=state.station))
r = everyone.loc[station]

if r["status"] == "On alert":
    st.error(f"**On alert now.** {station} is {room(r['gap_to_alert'])} its alert level.", icon="🚨")
elif pd.notna(r["chance"]):
    answer(r["chance"], f"{station} is {room(r['gap_to_alert'])} its alert level.")
elif r["status"] == "Not rising fast":
    with st.container(border=True):
        st.markdown(f"**Not rising fast, so there is no chance to show.** {station} changed by {r['rise_3h']:+.2f} m in the last "
                    f"3 hours and is {room(r['gap_to_alert'])} its alert level. The model needs a rise of at least 0.2 m.")
else:
    with st.container(border=True):
        st.markdown(f"**No recent reading.** {station} does not have enough readings from the last few hours.")

if pd.notna(r["level"]):
    with st.container(horizontal=True, gap="medium"):
        st.metric("Level now", f"{r['level']:.2f} m", width="content")
        st.metric("Alert level", f"{r['alert_level']:.2f} m", width="content")
        if pd.notna(r["rise_3h"]):
            st.metric("Rise in 3 hours", f"{r['rise_3h']:+.2f} m", width="content")
if pd.notna(r["rise_1h"]) and abs(r["rise_1h"]) > 1:
    st.info("The level changed by more than 1 m in one hour. It may be real, or a typing mistake in the reading.")
if pd.notna(r["chance"]):
    st.button("Try other values for this river", type="primary", on_click=start_from, args=(f"{station}, {now:%d %b %H:%M}", r))

# the level in the last 3 days
past = readings[(readings["gauge"] == station) & (readings["Observation_Time"] > now - pd.Timedelta(days=3))]
if len(past):
    level = alt.Chart(past).mark_line(color=BLUE, point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("Observation_Time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True)),
        y=alt.Y("water_level:Q", title="Water level (m)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Observation_Time:T", format="%d %b %H:%M", title="Time"),
                 alt.Tooltip("water_level:Q", format=".2f", title="Level (m)")])
    limit = pd.DataFrame({"y": [past["alertpull"].iloc[-1]], "text": ["Alert level"]})
    rule = alt.Chart(limit).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(y="y:Q")
    text = alt.Chart(limit).mark_text(color=ORANGE, align="left", dx=5, dy=-8, fontSize=13).encode(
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
    st.caption(f"Rough guess of the time: if an alert comes in the next 48 hours, it would be in about {r['hours_left']:.0f} hours. "
               "Do not rely on it. In testing this guess was wrong by about 10 hours on average.")
