# Marketing Mix Modeling (MMM): a storytelling demo

**Maplecrest National Bank** is a *fictional* Toronto-headquartered bank, sized like one of the ten largest retail
banks in North America. This project builds a beginner-friendly Marketing Mix Model for it on **synthetic data**,
and tells the results as a story in a **Streamlit app** made for marketing stakeholders.

> MMM applies statistics (econometrics) to historical data to measure the impact of every sales driver,
> calculate ROI and marginal ROI, and predict future performance.

All names, campaigns and numbers are invented for teaching purposes. The only public data used is the
Bank of Canada policy rate.

---

## What the app covers

| Chapter | What it shows |
|---|---|
| ★ The 60-second story | Executive summary: 4 numbers, 4 findings, 1 chart, 3 actions |
| 1. What is MMM? | Adstock (carry-over) and saturation (diminishing returns), with interactive charts |
| 2. MMM in the marketing strategy | MMM vs brand tracking, creative testing, experiments and attribution; the planning cycle; history |
| 3. Meet the bank | The KPIs, spend by channel, overlapping campaigns timed to life moments, outside factors |
| 4. What drives new accounts? | Model fit and a week-by-week split of accounts into base + 8 channels |
| 5. Brand: the long game | How brand media build consideration, and how consideration turns into accounts (short vs long-term ROI) |
| 6. Creative: the multiplier | Does the TV pre-test score predict in-market results, and what is a better ad worth? |
| 7. ROI & marginal ROI | ROI vs mROI per channel, response curves |
| 8. Budget planner & forecast | What-if sliders, creative quality, a one-click optimiser and a 52-week forecast |
| 9. Recommendations | The story in five sentences and an action table |
| 10. Can we trust the model? | Hold-out test, recovery of the known truth, stability across 6 simulated worlds, a checklist for any MMM |
| 11. Behind the scenes | Method, fitted parameters, limitations, glossary |

A **"Who is in the room?"** switch in the sidebar (Executive / Marketing / Analyst) changes the depth of detail.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The fitted results are already saved in `data/model_results.pkl`, so the app opens straight away.
To rebuild everything from scratch (data, models and validation tests, about 30 seconds):

```bash
python src/run_pipeline.py
```

## Project structure

```
app.py                         Streamlit storytelling app
src/generate_data.py           Creates the synthetic weekly data (and the hidden "answer key")
src/mmm_model.py               The model: adstock, saturation, two-stage regression, ROI, optimiser, forecast
src/run_pipeline.py            One command: generate data, fit models, run validation, save results
data/bank_mmm_weekly.csv       The dataset an analyst would receive (209 weeks, 2022 to 2025)
data/boc_policy_rate_monthly.csv  Bank of Canada policy rate (public data)
data/true_parameters.csv       The true effects used to simulate the data (for checking the model)
data/model_results.pkl         Saved model results used by the app
docs/presenter_guide.md        A 5-minute talk track and likely questions
```

## The data

One row per week, January 2022 to December 2025:

* **Business KPI:** `new_accounts`, new customer accounts opened (chequing, savings, cards, mortgages)
* **Brand KPI:** `brand_consideration`, % of surveyed adults who would consider the bank (noisy weekly tracker)
* **8 channels** (weekly spend, $K): TV, Paid Search, Social, Display, Radio, Out-of-Home, Email/CRM, Branch Promotions
* **TV creative:** which ad was on air, its style (emotional story or rational product) and its pre-test score (1 to 5 stars)
* **4 overlapping campaigns:** Tax Season, Spring Mortgage, Back-to-School, Holiday Cashback Card
* **Controls:** Bank of Canada policy rate, holidays (Canadian and US Thanksgiving, Christmas, New Year),
  competitor promotion index; trend and seasonality are modelled inside

How the synthetic "true world" works: brand media slowly build consideration, consideration lifts accounts,
every channel also has a short-term effect, and better TV creative works harder per dollar.

## The model (in plain words)

1. **Adstock:** an ad keeps working for a while after it airs (each week keeps a share of last week's effect).
2. **Saturation:** each extra dollar works a little less hard than the one before (an S-shaped "Hill" curve).
3. **Brand equation:** brand consideration = base + slow-building effects of TV, Out-of-Home, Social, Radio + competitors.
4. **Sales equation:** new accounts = baseline + trend + seasonality + rates + holidays + competitors
   + k × consideration + short-term effects of all 8 channels.
5. Carry-over and saturation settings are found with a simple **grid search**; the coefficients with
   **least squares**, with media effects forced to be positive.

Each channel's **total** effect = short-term effect + long-term effect through brand consideration.
From the model we compute contributions, ROI, marginal ROI, response curves, an optimal budget split and a forecast.

## How we check the model

* **Hold-out test:** hide the last 26 weeks, fit on the rest, predict the hidden weeks.
* **Truth recovery:** because the data is synthetic, compare estimates with the true effects.
* **Stability:** simulate 6 more datasets with the same true effects and different noise, refit, compare ROI ranges.
* **Creative check:** does adding the pre-test score improve the model, and do the errors of a model *without*
  it line up with the score?

The checks show what you would expect in real life: big, frequently varied channels are measured well, while small
channels have wide ranges and should be confirmed with experiments before big budget moves.

## Limitations

This is a teaching model, kept simple on purpose. Production MMMs usually add Bayesian priors, regional data,
calibration with experiments and full uncertainty ranges (see, for example, Google's Meridian, Meta's Robyn or
PyMC-Marketing).
