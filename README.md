# Sri Lanka river alert countdown

**Open the app:** https://sri-lanka-river-alert.streamlit.app

**Get the dataset:** https://huggingface.co/datasets/renulucshmi/sri-lanka-river-levels-alerts

**Question:** when a Sri Lankan river is rising, will it reach its alert level in the next 12 hours, and about how long is left?

The main model is an **Explainable Boosting Machine (EBM)**. It learns one graph per feature and adds them up, so every warning can be read and checked. A **Random Survival Forest** gives a rough estimate of the hours left. The data is water level and rainfall readings from the Irrigation Department. It is coursework for CM4371 Machine Learning, University of Moratuwa. It is **not** an official flood warning.

## Project structure

```
app.py               the app
notebooks/           run these in order
  01_collect_data.ipynb      joins my readings with the older ones
  02_clean_data.ipynb        removes errors and marks the alerts
  03_features_target.ipynb   makes the features and draws the data
  04_train_compare.ipynb     tunes, trains and compares the models
  05_explain_shap.ipynb      shows why the model warns, and checks it with SHAP
src/                 shared code
  collect_river_data.py      collects river readings from the Irrigation Department
  collect_weather_data.py    collects hourly weather from Open-Meteo
  river_live.py              prepares live readings for the app
  river_model.py             model code used by the notebooks and the app
data/raw/            readings before cleaning
data/processed/      cleaned readings and the table used for training
model/               the trained model and its scores
graphs/              all graphs, in the order they appear in the notebooks
```

## Data sources

The cleaned data is published on [Hugging Face](https://huggingface.co/datasets/renulucshmi/sri-lanka-river-levels-alerts). It was made from these sources:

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
- **Split by time:** settings were tuned on 1 August to 9 September. The models were compared, and the warning line was set, on 10 September to 13 October. The test months start on 16 October.
- **Tuning:** 8 combinations for EBM, 16 each for CatBoost and LightGBM, and 3 each for the Survival Forest and random forest.
- **Flood rule:** more rain, a faster rise or fewer metres left can never lower the risk in the EBM. This improved the tuning score in all four comparisons in notebook 04 (0.42 to 0.43 with the rule, 0.38 to 0.40 without).

## Results

"Will it reach the alert level within 12 hours?" The first column is the period used to compare the models. The other columns are the test months.

| Model | PR-AUC, compare period | PR-AUC, test | Recall | Precision | MCC |
|---|---|---|---|---|---|
| LightGBM | 0.531 | 0.472 | 0.748 | 0.261 | 0.383 |
| CatBoost | 0.509 | 0.464 | 0.681 | 0.308 | 0.406 |
| Survival Forest | 0.506 | 0.449 | 0.691 | 0.289 | 0.392 |
| Random forest (baseline) | 0.525 | 0.432 | 0.721 | 0.263 | 0.377 |
| **EBM (main model)** | **0.520** | **0.430** | 0.705 | 0.232 | 0.339 |
| Logistic regression (baseline) | 0.533 | 0.398 | 0.715 | 0.307 | 0.416 |
| Metres left (simple rule) | 0.345 | 0.369 | 0.634 | 0.278 | 0.363 |
| Naive Bayes (baseline) | 0.303 | 0.164 | 0.567 | 0.146 | 0.195 |

Scores can change by about 0.01 on another computer. `model/model_results.csv` holds the scores of the latest run.

A guessing model would have a PR-AUC of 0.063 on the test months. The EBM warned at least once before 85 of 89 alerts.

**Why EBM is the main model:** not because it has the best score. It scores about the same as random forest, and a little below LightGBM and CatBoost. It is the main model because people must be able to check a flood warning, and an EBM can be read completely.

**Hours left:** on the 696 test rows where an alert really came, the Survival Forest was wrong by 9.9 hours on average. Always guessing 11 hours was wrong by 12.2 hours. So this is only a rough guide.

## Why the model warns

The strongest features are the rain across the river basin in the last 12 hours, then the metres left before the alert level, then the rise in the last hour. SHAP agrees with the EBM's own graphs. This explains what the model learned, not what causes a flood.

## Limits

- Less than one year of data, so it cannot learn yearly seasons.
- Some overfitting: the EBM's ROC-AUC is about 0.92 on the training months and 0.86 on the test months.
- About 3 in 4 hourly warnings are false, because the warning line was set to avoid missing floods.
- The first warning typically comes only 2 hours before the alert.
- LightGBM scores slightly better than the EBM (95% range of the PR-AUC difference: -0.084 to -0.001). The EBM is clearly better than Naive Bayes. Its differences from the other models could be luck, for example -0.045 to +0.040 against random forest.
- At its warning line, logistic regression gave fewer false warnings than the EBM.
- The test months were looked at while the project was being developed, so the final scores may be slightly hopeful.
- Weather was tested as extra features on the training months. It gave no clear gain, so the model uses river data only.
- The limits used for cleaning (1 m, 30 minutes, 200 mm) are our own choices.

## Run it

```
python -m pip install -r requirements.txt
python -m pip install --no-deps scikit-survival==0.28.0
```

Then run the notebooks in the `notebooks` folder in order, 01 to 05. `scikit-survival` is installed separately because one of its helpers, `ecos`, needs a C++ compiler on Windows. This project does not use `ecos`.

## The app

```
python -m streamlit run app.py
```

The app is online at https://sri-lanka-river-alert.streamlit.app. The command above runs it on your own computer. **Live now** needs the internet. **Replay a past day** works without it. The app shows every station, the chance of an alert within 12 hours, why the model gave that chance, and a what-if tool. The model gives a chance only for rivers that are below the alert level and rose at least 0.2 m in 3 hours, because it was trained only on those moments.

## AI assistance

The code and this README were written with help from Claude (AI).
