# CLAUDE.md

Context for Claude Code when working in this repository.

## Language

Write everything in **English**: code, comments, markdown cells, commit messages and replies. Some source material (`notas.txt`, the `metricas` helpers) is in Portuguese. Translate it when you use it.

## The challenge

The Rhine Freight Challenge is a Closer data science challenge for a European energy company (brief: `ChallengeDS.pdf`, background: `README.md`).

- **Question:** what is the Rhine barge freight price **5 business days ahead**?
- **What the business cares about most:** the **extreme spike periods**, when the price rises sharply. That's where the opportunities are. Catching the peaks matters more than small gains in average error.
- **Business hypothesis:** the price depends on (1) Rhine water levels at the choke points (Kaub) and (2) supply and demand.

### Clarifications from the client (from `notas.txt`)

- **Use today's data** to predict the price 5 business days ahead. Don't use forecasts of future conditions.
- **The target is `Freight` only.** `freight_ar` (the price where the river reaches the sea) isn't relevant. It has no data before 2016. It existed then but wasn't recorded.
- **Predict business days only**, not weekends.
- **Test data (2019)** arrives about one week before the presentation. Use it **only for the final evaluation**, never for tuning.
- Over- and under-prediction cost the same.
- The client is interested in anything we can find about supply and demand.
- Fuel prices in the data (`Mogas_Flat`, `Diesel_Flat`, `Heating_Flat`, `Brent_flat`) are Karlsruhe prices.

## Data

All CSVs use `;` as the separator, and dates are `dd/mm/yyyy`. Load with `pd.read_csv(path, sep=";")`, and parse dates with `dayfirst=True`.

| File | Columns | Notes |
|------|---------|-------|
| `data/RhineFreightData.csv` | `Date`, `Freight`, `Mogas_Flat`, `Brent_flat`, `Diesel_Flat`, `Heating_Flat`, `Kaub_level`, `freight_ar` | 2013–2018, business days. `Kaub_level` is the water level at Kaub. |
| `data/WeatherDataBasel.csv` | `date`, temperature, `precip`, `totalsnow`, humidity, pressure, wind, etc. | Starts in 2009. Basel only, a single point far upstream. |
| 2019 test data | Same format as the development file | Not supplied yet. Section 10 of notebook 03 has a commented-out loader. |

## Current notebooks

Only two notebooks are current. **Work in these:**

1. **`notebooks/03_feature_engineering_and_modelling.ipynb`**: the clean, presentation-ready modelling notebook. Sections: question and metrics → data prep → simple rules (baseline) → ML models → diagnosis → momentum/ARX point forecast (with a Diebold-Mariano test) → quantile risk band → low-water alert → conclusions → final models for 2019 → appendices (weather → Kaub, other experiments, LSTM).
2. **`notebooks/02_initial_feature_engineering_reorganized_claude_copy.ipynb`**: the full experimental notebook, using the structure the user asked for:
   - Baseline, features, two training splits (expanding and rolling walk-forward)
   - Predicting Freight: Lasso (all / Freight features / delta), Ridge (+ delta), XGBoost (+ delta, SHAP), previous models on Freight features
   - Predicting Kaub level: Lasso on weather, "making it rain"
   - Predicting Freight with the Kaub prediction (with and without Kaub features)
   - ARX
   - Quantile regression (risk band) with recalibration
   - Diagnosis, momentum model, block-bootstrap validation, regime-calibrated band, low-water alert, conclusions

Every other notebook (`01_*`, `EDA.ipynb`, `Modeling.ipynb`, the other `02_*` files and their copies) is **older work**. Use them for reference only and don't edit them unless asked. `EDA.ipynb` holds the exploratory analysis that notebook 03 cites.

### Conventions in the notebooks

- Validation is walk-forward with `TimeSeriesSplit`, in two schemes: **expanding** and **rolling**. Never shuffle, and never leak future data into features.
- Each section ends with a **pandas results DataFrame** built with the `metricas` / `metricas_pct` helpers. Show the **average across folds**. Show per-fold results only occasionally.
- In each section's final results table, **highlight the rows for the new models** introduced in that section.
- The benchmark is **"today's price"** (naive persistence). Report every model against it.
- Delta models predict the change from today and then add it back to today's price.
- Keep the quantile regression section as it is.

## Findings so far

- No ML model clearly beats the "today's price" baseline on average error. The momentum/ARX model gives a small improvement, which bootstrap and Diebold-Mariano tests check.
- Models only find useful signal in today's `Freight` and `Kaub_level` and their trends. Basel weather adds little, since one upstream point isn't enough to forecast river levels.
- The relationship with the river holds mainly on low-water days. Below a threshold, the price reacts disproportionately.
- Because point forecasts are hard to improve, the value for the client comes from three extra outputs: a **risk band** (quantile regression, conformal recalibration), a **low-water alert** model, and an explanation of risk periods.
- Open question for the client: smoother forecasts (lower maximum error) or more aggressive ones (better at trends, larger maximum error)?

## Presentation (10 December 2026, about 30 minutes)

The client wants to see the process, not just the results: the EDA, what drove the modelling decisions, justified changes of direction, and the relevant models (not all of them). Keep the storytelling.

Planned outline:
1. Challenge context
2. The data
3. EDA: insights, risk periods, what we expected to matter for the models
4. Baselines: "today" and momentum
5. How a model would work with the given features (rain and snow)
6. Models: explain the metrics first, then quantile regression, then predict Kaub level and freight with Kaub, roughly in chronological order. **Don't present the LSTM.**
7. Conclusions, limitations and deliverables

Use client-friendly metrics. Project deliverables should include a test notebook (for the 2019 data) that is separate from the analysis notebooks.

## Open to-dos (from `notas.txt`)

- Define and explain the metrics
- Validate results with bootstrapping
- Understand and improve the alarm (low-water alert) model
- Try a basic alarm model, such as the average price during low-level periods

## Environment

- Windows, with Python and Jupyter. Install dependencies from `requirements.txt`.
- The notebooks also import `xgboost`, `scipy`, `shap` and `torch` (LSTM appendix), which aren't in `requirements.txt` yet.
- `setuptools<81` is needed for `ydata-profiling`.
- Outputs: charts go to `charts/`, profiling reports and figures to `reports/`.
