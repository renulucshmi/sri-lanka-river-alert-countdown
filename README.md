# Sri Lanka river alert countdown

**Question:** when a Sri Lankan river is rising, how many hours are left until it reaches its alert level?

This project uses **survival analysis** (time until an event) on water level and rainfall readings from the Irrigation Department. It is coursework for CM4371 Machine Learning, University of Moratuwa. It is **not** an official flood warning.

## Files

| File | What it does |
|---|---|
| `collect_river_data.py` | Collects river readings from the Irrigation Department's public map service |
| `collect_weather_data.py` | Collects hourly weather for each station from Open-Meteo |
| `01_collect_data.ipynb` | Joins my readings with the older ones |
| `02_clean_data.ipynb` | Removes errors and marks the alerts |
| `03_features_target.ipynb` | Makes the features and the "hours until alert" target |
| `04_train_compare.ipynb` | Trains and compares the models |
| `05_explain_shap.ipynb` | Explains the model's warnings with SHAP |
| `river_clean.csv` | The cleaned dataset |
| `river_features.csv` | The table used for training and testing |
| `weather_collected_by_me.csv` | The weather data |
| `river_model.pkl` | The chosen model |

## Data sources

| Data | Period (2026) | Source |
|---|---|---|
| Older river readings | 19 Feb to 23 Dec | [hhumal's GitHub collection](https://github.com/hhumal/Irrigation-Dept-Manual-River-Gauge-Readings) of Irrigation Department readings (its README states the MIT License) |
| My river readings | from 21 Dec | [Irrigation Department map service](https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services/gauges_2_view/FeatureServer/0), which keeps about the last 7 days |
| Weather | from 12 Feb | [Open-Meteo](https://open-meteo.com/) (CC BY 4.0). These are modelled values, not measurements |

## What was removed, and why

| Problem | Action | Count |
|---|---|---|
| Stations that cannot be used (Ampara, Thambuththegama, Weraganthota) | Removed | 3 stations |
| Rainfall above 200 mm in one reading | Treated as missing | 3 |
| Missing rainfall | Filled with 0 and marked in `rain_missing` | 8,798 |
| Same station entered again within 30 minutes | Kept the later reading | 12,608 |
| Level jumps more than 1 m and comes straight back | Removed as a typing mistake | 74 (9 looked like alerts) |

Result: **262,868 readings from 38 stations, with 259 alert starts.**

## Method

- **Rows:** hours when a river is below its alert level and rose at least 0.2 m in 3 hours.
- **Target:** hours until the alert level, up to 48 hours. If no alert is seen, the row is *censored*, not counted as "never".
- **Split by time:** train before mid-October, test from 16 October. Settings were chosen using September and October only.

## Results on the test months

Yes/no measures ask: "will it reach the alert level within 12 hours?"

| Model | PR-AUC | C-index | Recall | Precision |
|---|---|---|---|---|
| Metres left (simple rule) | 0.369 | 0.766 | 0.641 | 0.275 |
| Logistic regression | 0.341 | 0.790 | 0.577 | 0.295 |
| Cox regression | 0.369 | **0.793** | **0.765** | 0.262 |
| **Random Survival Forest** (chosen) | **0.465** | 0.774 | 0.725 | 0.256 |

A guessing model would have a PR-AUC of 0.063. The forest warned at least once before 85 of 89 alerts.

## Why the model warns (SHAP)

The strongest features are the metres left before the alert level, then the rain across the river basin in the last 12 hours, then the rain at the station in the last 3 hours. SHAP explains what the model learned, not what causes a flood.

## Limits

- Less than one year of data, so it cannot learn yearly seasons.
- About 3 in 4 hourly warnings are false, because the warning line was set to avoid missing floods.
- The first warning typically comes only 3 hours before the alert.
- The forest's lead over the simple rule may be luck: the 95% range of the PR-AUC difference is -0.004 to +0.183.
- Weather was tested as extra features on the training months. It gave no clear gain, so the model uses river data only.
- The limits used for cleaning (1 m, 30 minutes, 200 mm) are our own choices.

## Run it

```
python -m pip install -r requirements.txt
python -m pip install --no-deps scikit-survival==0.28.0
```

Then run the notebooks in order, 01 to 05. `scikit-survival` is installed separately because one of its helpers, `ecos`, needs a C++ compiler on Windows. This project does not use `ecos`.

## AI assistance

The code and this README were written with help from Claude (AI).
