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

The app has **two separate pages** (switch at the top of the sidebar).

### 📊 Executive story
Written for decision-makers. Every chapter opens with a headline that states the insight and a single key takeaway,
then the chart that proves it. Previous / next buttons let you present it like a deck.

| Chapter | Headline question |
|---|---|
| ★ Executive summary | The 4 numbers, 4 learnings and 4 decisions, on one screen |
| 1. The business question | What is our marketing really buying us? The questions the review answers, and a nine-year timeline with the major external events |
| 2. Business & brand scorecard | Accounts, deposits, revenue, cost per account, the brand funnel, and every data source |
| 3. What drives new accounts | How much comes from our base, and how much from each channel? |
| 4. Brand: the long game | How much value arrives later, through brand consideration? |
| 5. One brand, many businesses | Marketing's value across personal banking, business banking, direct investing and insurance; where MMM does not fit (Commercial Banking, Capital Markets) and what to measure instead |
| 6. Creative: the multiplier | Do pre-test scores predict in-market results, and what is a better ad worth? |
| 7. Price & competition | Should we change the sign-up bonus or savings rate, and by how much? What do rivals' ads cost us (share of voice)? |
| 8. Where the next dollar works hardest | ROI vs marginal ROI, response curves |
| 9. Plan & forecast | What-if sliders, the recommended plan and a 52-week forecast |
| 10. Budget reallocation forecast | Which channels to cut, where the money goes, and the revenue impact next year |
| 11. Recommendations & decisions | Budget moves with a stability rating, decisions and owners |
| 12. How confident are we? | Hold-out test, recovery of the true answer, stability across 6 re-runs |
| 13. Appendix: method | How the analysis was done, and its limits |

The **Budget reallocation forecast** keeps the total budget fixed and shows: a "from → to" flow of the money moved,
a waterfall of next year's revenue change by channel, and a monthly forecast of the extra revenue as it builds up.
Three scenarios (Cautious ±20%, Recommended ±50%, Bold ±80% per channel) and a switch to hold the *test first*
channels at today's budget. Helpers: `reallocation_flows()` and `revenue_impact_forecast()` in `src/mmm_model.py`.

Charts colour the 12 channels by family (brand & reach, digital performance, direct & CRM, branch) and always label
each channel, since 12 separate colours could not be told apart. The app uses an orange theme.

A **toolbar** at the top of every chapter jumps straight to any chapter; the sidebar list and the previous / next
buttons still work.

A **Detail level** switch (Executive / Detailed / Analyst) adds tables, extra charts and method notes when needed.

### 🎓 Beginner's guide to MMM
Eleven short lessons in plain language, kept apart from the executive story: MMM in one minute, the building blocks,
adstock, saturation, brand vs short-term effects, ROI vs marginal ROI (worked example), moving budget and
forecasting the result, how the model learns,
where MMM fits in marketing strategy, how to read each chart, and a glossary with a quick quiz.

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
app.py                         Streamlit entry point (two pages)
views/executive_story.py       Page 1: the results, told for decision-makers
views/beginners_guide.py       Page 2: MMM concepts in simple terms
.streamlit/config.toml         Colour theme (dark sidebar, orange accents)
src/ui_common.py               Shared colours, chart style and loading of results
src/generate_data.py           Creates the synthetic weekly data (and the hidden "answer key")
src/mmm_model.py               The model: adstock, saturation, two-stage regression, ROI, optimiser, forecast
src/run_pipeline.py            One command: generate data, fit models, run validation, save results
data/bank_mmm_weekly.csv       The dataset an analyst would receive (470 weeks, 2017 to 2025)
data/boc_policy_rate_monthly.csv  Bank of Canada policy rate (public data)
data/brand_tracker_monthly.csv    Monthly brand funnel tracker (synthetic, third-party style)
data/external_events.csv          Major external events with their real dates (timeline markers)
data/true_parameters.csv       The true effects used to simulate the data (for checking the model)
data/true_parameters_by_line.csv  The same answer key for the other business lines
data/model_results.pkl         Saved model results used by the app
docs/presenter_guide.md        A 6-minute talk track and likely questions
```

## The data

One row per week, January 2017 to December 2025, so the review covers COVID-19, the rate and inflation shock,
and the 2025 tariff and geopolitical shocks:

* **Business KPI:** `new_accounts`, new customer accounts opened (chequing, savings, cards, mortgages)
* **Brand KPI:** `brand_consideration`, % of surveyed adults who would consider the bank (noisy weekly tracker)
* **12 channels** (weekly spend, $K), the mix a large Canadian bank typically buys: TV, Online Video / CTV, Sports
  Sponsorships, Out-of-Home, Radio & Audio, Paid Search, Social, Online Display, Affiliates & Comparison Sites,
  Email / CRM, Direct Mail, Branch Promotions. Spend shifts from traditional to digital over the nine years, and
  out-of-home, branch and sponsorship budgets are cut during lockdowns
* **TV creative:** which ad was on air, its style (emotional story or rational product) and its pre-test score (1 to 5 stars)
* **4 overlapping campaigns:** Tax Season, Spring Mortgage, Back-to-School, Holiday Cashback Card
* **Controls:** Bank of Canada policy rate, holidays (Canadian and US Thanksgiving, Christmas, New Year),
  competitor promotion index, weather (`severe_weather_days`: storm, extreme-cold or heavy-rain days that keep
  people away from branches); trend and seasonality are modelled inside
* **COVID-19 and the economy:** `covid_restrictions` (0 to 1, shaped like Canada's lockdown timeline) and
  `consumer_confidence` (100 = normal), which dips with the major external events
* **Business metric:** `new_deposits_m`, opening deposits brought in by the new accounts ($M)
* **Pricing and competition:** `signup_bonus` (our cash bonus for a new chequing account, two offers a year at
  different amounts), `savings_rate_premium` (our savings rate minus the big-bank average, in points) and
  `competitor_media_m` (rival banks' combined advertising, $M per week, used for share of voice)
* **Other business lines** (same brand, same media): `new_business_accounts` (Maplecrest Business, small-business
  accounts), `new_investing_clients` (Maplecrest Direct Investing; follows `market_index`, a synthetic stock-market
  index with the 2020 crash and 2022 sell-off) and `new_insurance_policies` (Maplecrest Insurance). Commercial Banking
  and Capital Markets are left out on purpose: a few large, relationship-led deals a year don't suit weekly MMM.
* **Monthly brand funnel tracker** (`data/brand_tracker_monthly.csv`): aided awareness, consideration and preference
  from a survey of 1,500 adults a month, like the trackers third-party research firms run

How the synthetic "true world" works: brand media slowly build consideration, consideration lifts accounts,
every channel also has a short-term effect, and better TV creative works harder per dollar.

## The model (in plain words)

1. **Adstock:** an ad keeps working for a while after it airs (each week keeps a share of last week's effect).
2. **Saturation:** each extra dollar works a little less hard than the one before (an S-shaped "Hill" curve).
3. **Brand equation:** brand consideration = base + slow-building effects of TV, Online Video, Sports Sponsorships,
   Out-of-Home, Social and Radio + competitors.
4. **Sales equation:** new accounts = baseline + trend + seasonality + rates + holidays + competitors + weather
   + COVID-19 restrictions + consumer confidence
   + k × consideration + short-term effects of all 12 channels.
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
