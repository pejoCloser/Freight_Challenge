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

- **The Kaub water level drives the price, but non-linearly.** The price is flat at normal levels and climbs steeply below about 80–100 cm (median price ≈ 192 below 80 cm vs ≈ 42 above 200 cm).
- **"Today's price" is hard to beat.** No machine-learning model clearly beats it, because none of the available variables signal a jump *before* it starts. Fuel prices and the Basel weather data add no predictive value.
- **A simple momentum model wins.** It predicts the 5-day % change from the recent % changes and is about **10% more accurate than today's price**, both overall and on low-water days.
- **Jumps are handled with risk tools instead of a single number:**
  - a **90% risk ceiling**: a price level next week's price should stay below 9 days out of 10;
  - a **two-level low-water alert**: the probability that Kaub falls below **130 cm (amber)** or **100 cm (red)** within 10 business days.

| | Validation 2014–2018 (walk-forward) | Test 2019 |
|---|---|---|
| Average error, momentum vs today's price | 6.30 vs 6.97 (**+10%**) | 11.38 vs 12.77 (**+11%**) |
| Average error on low-water days | 20.82 vs 23.34 (**+11%**) | 24.30 vs 27.16 (**+11%**) |
| 90% risk ceiling coverage (target 90%) | 87% | 89% |
| Low-water alerts, ROC-AUC (amber / red) | 0.90 / 0.93 | 0.96 / 1.00 |

---

## Quick start

### 1. Python version

Use **Python 3.15** (64-bit). The EDA and Modeling notebook use 3.15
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
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

When the environment is active, your terminal prompt starts with `(.venv)`. Activate it again every time you open a new terminal.

### 4. Open the notebooks

```bash
jupyter lab
```

Open `notebooks/EDA_new.ipynb` or `notebooks/Modeling_new.ipynb`, select the `.venv` kernel and choose **Run All**. In VS Code, open the notebook and pick the `.venv` interpreter in the top-right kernel picker.

> **Run the notebooks from the `notebooks/` folder.** They use relative paths (`../data`, `../charts`, …), so they expect to be opened from there.

---

## The notebooks

Only **two notebooks are current**. They are the deliverables:

| Notebook | What it does | Needs |
|---|---|---|
| **`notebooks/EDA_new.ipynb`** | Exploratory data analysis: data quality, what drives the price, why fuel prices and the Basel weather don't help, missing business days. | Both CSV files |
| **`notebooks/Modeling_new.ipynb`** | The final model: features, training, walk-forward validation on 2013–2018, scoring on the 2019 test data, retraining, and the daily forecast. | Freight file only |

**`EDA_new.ipynb` sections:** 0 Setup · 1 Load and check the datasets · 2 Freight over time · 3 Weather over time · 4 Joining the datasets.

**`Modeling_new.ipynb` sections:** 0 Settings · 1 Data · 2 Features · 3 Model · 4 Validation on 2013–2018 · 5 Test data · 6 Retrain from new data · 7 Forecast the latest day · 8 What else we tested.

Every other notebook in `notebooks/` (`01_*`, `02_*`, `03_*`, `04_*`, `EDA.ipynb`, `Modeling.ipynb`) is **earlier, experimental work**. It is kept for reference only. It includes the models we tried and dropped: Lasso, Ridge, XGBoost, ARX, predicting Kaub from the weather, and an LSTM.

---

## How to use the model

All settings are in **section 0 of `Modeling_new.ipynb`**. You only need to change the file paths there.

### Score the model on test data

1. Put the test file in `data/test/` (same format as the development data).
2. Set `TEST_FREIGHT` in section 0.
3. **Run All.** Section 5 scores the model trained on 2013–2018 against "today's price". Nothing is refitted on the test data.

The daily test forecasts are saved to `reports/test_forecasts.csv`.

### Retrain when new data arrives

1. In section 0, list in `RETRAIN_FILES` all the files that together hold the **full history** (2013 onwards), not just the new months. The risk band and the alerts learn from the few low-water episodes, so they need all of them.
2. Run sections 0–3, then **section 6**.

Section 6 first checks the new model on the last year (trained without it) and warns if it does worse than today's price. Each retrain is saved as a new dated file, `models/rhine_freight_models_<last training day>.joblib`, so you can always go back to an earlier model.

### Make the daily forecast

1. In section 0, set `FORECAST_FILES` to the file(s) with the latest data. They need **at least the last 20 business days**, because the features look back that far.
2. Run sections 0–3, then **section 7**.

Section 7 uses the most recent saved model and forecasts from the **last day in the file**. Each forecast is appended to `reports/forecast_log.csv` with these columns:

| Column | Meaning |
|---|---|
| `Forecast t+5` | Expected freight price in 5 business days |
| `90% ceiling t+5` | The price should stay below this level 9 times out of 10 |
| `P amber (< 130 cm in 10d)` | Probability that Kaub falls below 130 cm within 10 business days |
| `P red (< 100 cm in 10d)` | Probability that Kaub falls below 100 cm within 10 business days |
| `Regime` | `normal` or `low water` (Kaub below 100 cm today) |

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

**Known data issues** (details in `EDA_new.ipynb`):

- Both files end with fully empty rows (244 and 365); they are dropped.
- `Freight` has 15 missing values and `Kaub_level` 13.
- `freight_ar` is missing for 51% of the rows (everything before 2016).
- In the weather file, rain is recorded on only 34 of 3,652 days, so it is not usable.
- 93 business days have no data. They match market holidays (German, UK, 15 August, Christmas/New Year's Eve), so they are not filled.

---

## Repository structure

```
Freight_Challenge/
├── data/
│   ├── RhineFreightData.csv        # development data, 2013–2018
│   ├── WeatherDataBasel.csv
│   └── test/                       # 2019 test files
├── notebooks/
│   ├── EDA_new.ipynb               # ★ exploratory data analysis
│   ├── Modeling_new.ipynb          # ★ final model, test, retrain, forecast
│   └── ...                         # earlier experimental notebooks (reference only)
├── models/                         # saved models, one dated .joblib file per retrain
├── reports/
│   ├── forecast_log.csv            # every daily forecast made in section 7
│   ├── test_forecasts.csv          # daily forecasts on the test data
│   ├── *_profile.html              # ydata-profiling reports of the raw data
│   └── *.pptx                      # presentation decks
├── charts/                         # figures saved by the notebooks (EDA/, Modeling…)
├── ChallengeDS.pdf                 # challenge brief
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | The `.venv` kernel isn't selected, or the environment isn't active. Activate it and run `pip install -r requirements.txt` again. |
| `FileNotFoundError` for a CSV | Open the notebook from the `notebooks/` folder, or check the paths in section 0. |
| `No saved model in ../models` | Run section 6 (retrain) once before section 7 (forecast). |
| `The forecast needs at least the last 20 business days` | Add more recent history to the files in `FORECAST_FILES`. |
| Warning *"very few low-water days"* when retraining | You gave only part of the history. List every file from 2013 onwards in `RETRAIN_FILES`. |
| `ydata-profiling` won't install | It's optional: only needed to regenerate the HTML reports in `reports/`. Skip it, or install `setuptools<81` alongside it. |
| Activating `.venv` fails in PowerShell | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |

---

*Closer Consultoria Lda · Leonor Fandinga, Pedro Jorge*
