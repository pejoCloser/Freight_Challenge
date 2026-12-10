# The Rhine Freight Challenge

Forecasting the Rhine barge freight price **5 business days ahead**, and warning early about the **extreme periods** when the price jumps.

*Closer Consultoria · Data Science challenge for a European energy company · Leonor Fandinga, Pedro Jorge · December 2026*

---

## Contents

1. [Background](#background)
2. [The challenge](#the-challenge)
3. [Results in short](#results-in-short)
4. [Quick start](#quick-start)
5. [The notebooks](#the-notebooks)
6. [How to use the model](#how-to-use-the-model)
7. [Data](#data)
8. [Repository structure](#repository-structure)
9. [Troubleshooting](#troubleshooting)

---

## Background

The client is a European energy company that manufactures, stores and distributes conventional fuels and sustainable energies.

The Rhine is one of Europe's busiest inland waterways and the main route from the Amsterdam-Rotterdam-Antwerp (ARA) region to Germany and Switzerland. The freight price is a key part of transport cost. It drives how logistics teams book barges, and it feeds into trading decisions, because freight is a major driver of product prices in Germany.

## The challenge

> **What is the freight price, 5 business days ahead?**

Freight prices have **extreme periods** when the price rises sharply, and that is where most of the opportunities are. The business believes the price depends on:

1. **Rhine water levels.** Low water at choke points such as **Kaub** limits how many barges can pass and how much each one can carry.
2. **Supply and demand.**

Rules agreed with the client:

- Forecast with **today's data only**, not with forecasts of future conditions.
- The target is **`Freight`** only (`freight_ar` is out of scope).
- Forecast **business days only**.
- Over- and under-forecasting cost the same.
- The 2019 test data is used **only for the final evaluation**, never for tuning.

## Results in short

**From the EDA**

- **The Kaub water level is the main driver of the price, and the link is non-linear (L-shaped).** The price is flat at normal levels and climbs steeply at low water: median price ≈ 192 below 80 cm vs ≈ 42 above 200 cm (Pearson r = −0.55, rank correlation ρ = −0.71).
- **Extreme periods are rare.** Only 3–4 low-water episodes (2015, late 2016, 2018) produce all the big spikes (up to 360).
- **Fuel prices and the Basel weather add little.** The four fuel prices move together but are almost unrelated to freight (|r| ≤ 0.13). The weather file records rain on only 34 of 3,652 days, so it can't act as an early warning.

**From the modelling**

- **"Today's price" is hard to beat.** On most days the price barely moves, so "no change" is a strong benchmark. No machine-learning model clearly beats it, because none of the available variables signal a jump *before* it starts.
- **A simple momentum model wins.** It predicts the 5-day % change from the recent % changes (last 1 and 5 days). In the walk-forward validation it is **10% more accurate than today's price** overall and **11% more accurate on low-water days**, and the gain is statistically significant.
- **Jumps are handled with risk tools instead of a single number:**
  - a **90% risk ceiling**: a price level next week's price should stay below 9 days out of 10. It widens automatically when the river is low;
  - a **two-level low-water alert**: the probability that Kaub falls below **130 cm (amber)** or **100 cm (red)** within 10 business days.

| | Validation 2014–2018 (walk-forward) | Test 2019 |
|---|---|---|
| Days scored (of which low-water) | 1,205 (192) | 239 (1) |
| Average error (MAE), momentum vs today's price | 6.30 vs 6.97 (**+10%**, DM p = 0.001) | 5.25 vs 5.35 (**+2%**, DM p = 0.73) |
| MAE on low-water days | 20.82 vs 23.34 (**+11%**) | not meaningful (1 day) |
| 90% risk ceiling coverage, all days (target 90%) | 87% | 94% |
| 90% risk ceiling coverage, low-water days | 82% | not meaningful (1 day) |
| Low-water alerts, ROC-AUC (amber / red) | 0.90 / 0.93 | 0.77 / 0.86 |

**How to read the 2019 test.** 2019 was a calm year, with only one low-water day. In calm markets the price barely moves, so "today's price" is very hard to beat and the momentum model is only slightly better (+2%, not statistically significant). The model's added value shows up in volatile, low-water periods like 2015 and 2018, which the walk-forward validation covers. The risk ceiling held (94% coverage), and the alerts still separate risky days from safe ones well (ROC-AUC 0.77–0.86).

---

## Quick start

### 1. Python version

Use **Python 3.15** (64-bit). The `EDA` and `Modeling` notebooks were run with Python 3.15.
Check your version:

```bash
python --version
```

If you don't have Python 3.15, install it from [python.org](https://www.python.org/downloads/) (on Windows, tick **"Add python.exe to PATH"**).

### 2. Get the code

```bash
git clone https://github.com/pejoCloser/Freight_Challenge.git
cd Freight_Challenge
```

### 3. Create a virtual environment and install the packages

A virtual environment keeps this project's packages separate from the rest of your computer.

**Windows (PowerShell or Command Prompt):**

```bash
py -3.15 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

When the environment is active, your terminal prompt starts with `(.venv)`. Activate it again every time you open a new terminal.

### 4. Open the notebooks

```bash
jupyter lab
```

Open `notebooks/EDA.ipynb` or `notebooks/Modeling.ipynb`, select the `.venv` kernel and choose **Run All**. In VS Code, open the notebook and pick the `.venv` interpreter in the top-right kernel picker.

> **Run the notebooks from the `notebooks/` folder.** They use relative paths (`../data`, `../charts`, …), so they expect to be opened from there.

---

## The notebooks

Only **two notebooks are current**. They are the deliverables:

| Notebook | What it does | Needs |
|---|---|---|
| **`notebooks/EDA.ipynb`** | Exploratory data analysis: data quality, what drives the price (Kaub level vs fuel prices), price distributions, and why the Basel weather data can't be used. | Both CSV files |
| **`notebooks/Modeling.ipynb`** | The final model: features, training, walk-forward validation on 2013–2018, scoring on the 2019 test data, retraining, and the daily forecast. | Freight file only |

**`EDA.ipynb` sections:**

| # | Section | What we look at |
|---|---|---|
| 0 | Setup | Packages, imports, paths and chart style |
| 1 | Load datasets | Both files, empty rows, missing values over time, weather data-quality red flags |
| 2 | Time series analysis: Rhine Freight | Correlation matrix, freight vs Kaub (L-shaped link), freight and Kaub over time, energy prices, distributions |
| 3 | Weather features and Kaub level | Joining the datasets, the 5-day-ahead target, precipitation, why weather should help and why this data can't |

**`Modeling.ipynb` sections:**

| # | Section | What it does |
|---|---|---|
| 0 | Settings | File paths and model settings (the only cell you need to edit) |
| 1 | Data | Loads the freight file(s) and cleans gaps |
| 2 | Features | Momentum, risk-band and alert features (only information known on day *t*) |
| 3 | Model | Trains the three tools: momentum forecast, 90% risk ceiling, amber/red alerts |
| 4 | Validation on 2013–2018 | Walk-forward: each year 2014–2018 forecast by models trained only on earlier years |
| 5 | Test data | Scores the 2013–2018 model on the 2019 file, with nothing refit |
| 6 | Retrain from new data | Trains on a new file and saves the model |
| 7 | Forecast the latest day | Daily use: forecast from the last day in the file, appended to the log |
| 8 | What else we tested | Ideas we tried and dropped, and why |

### The three models (section 3)

1. **Momentum forecast:** Ridge regression of the 5-day % change on the 1-day and 5-day % changes. Forecast = today's price × exp(predicted change), capped to the range seen in training.
2. **90% risk ceiling:** quantile gradient boosting on the 5-day price change, then shifted (conformal calibration on the last 25% of training days) so it holds 90% of the time, **separately for normal and low-water days**.
3. **Amber / red alerts:** logistic regression for "Kaub falls below 130 / 100 cm within 10 business days", using only Kaub features (level, recent changes, recent minimum). Once the river is already below the threshold, the probability is set to 1.

### Drafts

Everything in **`notebooks/Drafts/`** is **older notebooks**: earlier versions of the EDA and modelling and experimental work. It is kept for reference only and is not needed to reproduce the results. It includes the models we tried and dropped (Lasso, Ridge with more features, XGBoost, ARX, predicting Kaub from the weather, an LSTM).

---

## How to use the model

All settings are in **section 0 of `Modeling.ipynb`**. You only need to change the file paths there.

| Setting | Meaning | Default |
|---|---|---|
| `TRAIN_FREIGHT` | Development data | `data/RhineFreightData.csv` |
| `TEST_FREIGHT` | Test data (`None` if not available) | `data/test/RhineFreightData_test.csv` |
| `RETRAIN_FILE` | File to retrain on in section 6 | `TRAIN_FREIGHT` |
| `FORECAST_FILE` | File with the latest data for section 7 | `TEST_FREIGHT` |
| `MODEL_PATH` | Where the trained model is saved | `models/rhine_freight_models.joblib` |

### Score the model on test data

1. Put the test file in `data/test/` (same format as the development data).
2. Set `TEST_FREIGHT` in section 0.
3. **Run All.** Section 5 scores the model trained on 2013–2018 against "today's price". Nothing is refitted on the test data.

The daily test forecasts (with the actual price 5 days later) are saved to `reports/test_forecasts.csv`.

### Retrain when new data arrives

1. In section 0, set `RETRAIN_FILE` to a CSV with the **full history** (2013 onwards), not just the new months. The risk ceiling and the alerts learn from the few low-water episodes, so they need all of them.
2. Run sections 0–3, then **section 6**.

The model is saved to `MODEL_PATH` and **overwrites the previous one**. To keep older models, copy the file or change `MODEL_PATH` before retraining (for example `rhine_freight_models_2019-12-28.joblib`, which is already in `models/`).

### Make the daily forecast

1. In section 0, set `FORECAST_FILE` to the file with the latest data. It needs **at least the last 20 business days**, because the features look back that far.
2. Run sections 0–3, then **section 7**.

Section 7 loads the model saved at `MODEL_PATH` and forecasts from the **last day in the file**. Each forecast is appended to `reports/forecast_log.csv` (a forecast made again for the same day replaces the old one), with these columns:

| Column | Meaning |
|---|---|
| `Forecast made on` / `Forecast for` | The last day in the file, and the date 5 business days later |
| `Freight today` / `Kaub today` | Price and Kaub level on the forecast day |
| `Regime` | `normal` or `low water` (Kaub below 100 cm today) |
| `Forecast t+5` | Expected freight price in 5 business days |
| `90% ceiling t+5` | The price should stay below this level 9 times out of 10 |
| `P amber (< 130 cm in 10d)` | Probability that Kaub falls below 130 cm within 10 business days |
| `P red (< 100 cm in 10d)` | Probability that Kaub falls below 100 cm within 10 business days |

Example (last day of the 2019 test file): on 30/12/2019, freight 70.35 and Kaub 311 cm → forecast for 06/01/2020 of **70.4**, ceiling **78.9**, amber 1%, red 0%.

The target date skips weekends but **not public holidays**.

---

## Data

| File | Content | Period |
|---|---|---|
| `data/RhineFreightData.csv` | `Freight` (target), fuel prices in Karlsruhe (`Mogas_Flat`, `Brent_flat`, `Diesel_Flat`, `Heating_Flat`), `Kaub_level` (cm), `freight_ar` | Business days, 2013–2018 |
| `data/WeatherDataBasel.csv` | Daily weather in Basel: temperature, humidity, cloud cover, pressure, rain, snow, wind… | Calendar days, 2009–2018 |
| `data/test/RhineFreightData_test.csv` | Test data, same format as the freight file | 2019 |
| `data/test/WeatherDataBasel_test.csv` | Test weather data, same format (not used by the final model) | 2019 |

**File format:** `;` as the separator and `dd/mm/yyyy` dates.

```python
import pandas as pd

df = pd.read_csv("data/RhineFreightData.csv", sep=";")
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
```

If numbers appear with decimal commas (e.g. `8,7`), add `decimal=","`. The modelling notebook detects this automatically.

**Known data issues** (details in `EDA.ipynb`):

- Both files end with fully empty rows (244 in the freight file, 365 in the weather file); they are dropped. That leaves 1,469 freight days and 3,652 weather days.
- `Freight` has 15 missing values and `Kaub_level` 13. The modelling notebook interpolates short Kaub gaps and drops days without a price (1,454 usable days).
- `freight_ar` is undocumented and missing for 51% of the rows (everything before 2016), so it isn't used.
- The four fuel prices are near duplicates of each other (r = 0.83–1.00); diesel and heating oil are practically the same series.
- In the weather file, rain is recorded on only 34 of 3,652 days (Basel gets 800+ mm a year), the UV columns are constant, and the temperature variables are near duplicates (r ≥ 0.96).
- 93 business days have no data. 62 match public holidays in Germany, Switzerland or the Netherlands; 31 are unexplained. They are not filled.

---

## Repository structure

```
Freight_Challenge/
├── data/
│   ├── RhineFreightData.csv        # development data, 2013–2018
│   ├── WeatherDataBasel.csv
│   └── test/                       # 2019 test files
├── notebooks/
│   ├── EDA.ipynb                   # ★ exploratory data analysis
│   ├── Modeling.ipynb              # ★ final model, validation, test, retrain, forecast
│   ├── Drafts/                     # older notebooks (reference only)
│   └── results/
├── models/                         # saved models (.joblib)
├── reports/
│   ├── forecast_log.csv            # every daily forecast made in section 7
│   ├── test_forecasts.csv          # daily forecasts on the test data
│   └── *_profile.html              # ydata-profiling reports of the raw data
├── charts/
│   ├── EDA/                        # figures saved by EDA.ipynb
│   └── Modeling/                   # figures saved by Modeling.ipynb (validation_2018.png, test.png)
├── requirements.txt
└── README.md
```

---


*Closer Consultoria Lda · Leonor Fandinga, Pedro Jorge*
