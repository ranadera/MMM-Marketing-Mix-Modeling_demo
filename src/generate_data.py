"""
generate_data.py
================
Creates the SYNTHETIC (made-up) weekly dataset for our fictional bank,
"Maplecrest National Bank" (MNB): a Toronto-headquartered retail bank, sized
like one of the ten largest in North America, operating in Canada and the US.

Why synthetic data?
-------------------
Real bank marketing data is confidential. By simulating the data ourselves we
also know the TRUE answer (how much each channel really drives), so we can
check whether our model recovers it. This is exactly how a measurement team can
pressure-test any MMM, whether it is built in-house or by a vendor.

What the data contains (one row per week, 4 years: Jan 2022 - Dec 2025)
------------------------------------------------------------------------
* Business KPI: ``new_accounts`` = new customer accounts opened per week
  (chequing, savings, credit cards, mortgages).
* Brand KPI: ``brand_consideration`` = % of surveyed adults who would consider
  MNB for their next bank product (a weekly brand tracker with survey noise).
* 8 marketing channels (weekly spend in $ thousands):
  TV, Paid Search, Social, Display, Radio, Out-of-Home (OOH), Email, Branch Promotions
* TV creative: which ad was on air, and its pre-test score (1 to 5 stars).
* 4 campaigns that overlap in time: Tax Season, Spring Mortgage,
  Back-to-School Student Banking, Holiday Cashback Card.
* Controls (not marketing): seasonality, trend, the Bank of Canada policy rate
  (public data, see data/boc_policy_rate_monthly.csv), holidays, a
  competitor promotion index and weather (``severe_weather_days``: days in the
  week with a winter storm, extreme cold or heavy rain, which keep people away
  from branches).
* Business metric: ``new_deposits_m`` = deposits brought in by the new accounts ($M).
* A separate MONTHLY brand funnel tracker (data/brand_tracker_monthly.csv), the
  kind a third-party research firm runs: aided awareness, consideration and
  preference from a survey of 1,500 adults a month.

How the "true world" works (the model does NOT see this)
---------------------------------------------------------
1. Brand media (TV, OOH, Social, Radio) slowly build brand consideration.
   The effect lasts for months (long adstock).
2. Higher consideration lifts new accounts every week (a "brand halo").
3. All channels also have a short-term, direct effect on new accounts.
4. Better TV creative (higher pre-test score) works harder per dollar.

Run it with:  python src/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from mmm_model import CHANNELS, geometric_adstock, hill_saturation

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 4  # fixed random seed so everybody gets exactly the same data

# ---------------------------------------------------------------------------
# 1. TRUE short-term parameters for each channel (hidden from the model)
#    mean_spend : average weekly spend in $K
#    decay      : adstock carry-over (0 = gone next week, 0.7 = long memory)
#    half_sat   : spend (as a multiple of mean spend) giving 50% of max effect
#    shape      : steepness of the saturation S-curve
#    max_effect : the most new accounts per week the channel could ever drive
# ---------------------------------------------------------------------------
TRUE_PARAMS = {
    "tv":            dict(mean_spend=450, decay=0.60, half_sat=1.0, shape=2.0, max_effect=4000),
    "paid_search":   dict(mean_spend=250, decay=0.10, half_sat=0.8, shape=1.0, max_effect=3500),
    "social":        dict(mean_spend=180, decay=0.30, half_sat=1.0, shape=1.5, max_effect=1400),
    "display":       dict(mean_spend=120, decay=0.20, half_sat=1.0, shape=1.0, max_effect=1200),
    "radio":         dict(mean_spend=90,  decay=0.40, half_sat=1.0, shape=1.5, max_effect=700),
    "ooh":           dict(mean_spend=110, decay=0.50, half_sat=1.2, shape=1.5, max_effect=600),
    "email":         dict(mean_spend=30,  decay=0.10, half_sat=1.0, shape=1.0, max_effect=1100),
    "branch_promos": dict(mean_spend=80,  decay=0.20, half_sat=1.0, shape=1.0, max_effect=1000),
}

# 2. TRUE long-term brand parameters: how brand media build consideration
#    max_points = the most consideration points (percentage points) a channel can add
BRAND_PARAMS = {
    "tv":     dict(decay=0.90, half_sat=1.0, shape=1.5, max_points=6.0),
    "ooh":    dict(decay=0.85, half_sat=1.0, shape=1.0, max_points=2.5),
    "social": dict(decay=0.80, half_sat=1.0, shape=1.0, max_points=1.5),
    "radio":  dict(decay=0.80, half_sat=1.0, shape=1.0, max_points=1.0),
}
BASE_CONSIDERATION = 28.0     # % considering MNB with no brand advertising at all
ACCOUNTS_PER_POINT = 400      # each extra consideration point = 400 more accounts per week
SURVEY_NOISE = 0.7            # weekly tracker sampling error (percentage points)
ACCOUNTS_PER_STORM_DAY = 220  # each severe-weather day keeps about 220 account openings away
AVG_DEPOSIT = 6500            # average opening deposit per new account ($)
TRACKER_SAMPLE = 1500         # monthly brand tracker sample size

# 3. TV creatives: one ad "rotation" roughly every 6 months, with a pre-test score
#    (1 to 5 stars). Emotional, story-led ads tend to score higher than rational,
#    product-led ads (a well-known finding in marketing science).
CREATIVES = [
    ("First Home, First Key",    "Emotional story", 4.5),
    ("Rates Explained",          "Rational product", 2.0),
    ("Big Moves",                "Emotional story", 3.5),
    ("The Cashback Song",        "Emotional story", 4.0),
    ("Fine Print, Made Simple",  "Rational product", 2.5),
    ("Every Season",             "Rational product", 3.0),
    ("Neighbours",               "Emotional story", 4.5),
    ("Switch in 5 Minutes",      "Rational product", 2.5),
]

# 4. Campaigns: (column, start month-day, end month-day, channels boosted, boost factor)
CAMPAIGNS = [
    ("campaign_tax_season",       "01-08", "04-15", ["paid_search", "email", "branch_promos"], 1.6),
    ("campaign_spring_mortgage",  "03-01", "05-31", ["tv", "paid_search", "radio"], 1.7),
    ("campaign_back_to_school",   "08-01", "09-20", ["social", "display", "ooh"], 1.9),
    ("campaign_holiday_cashback", "11-01", "12-24", ["tv", "social", "email", "ooh"], 1.8),
]


def make_calendar() -> pd.DataFrame:
    """Weekly calendar (weeks start on Monday)."""
    return pd.DataFrame({"week": pd.date_range("2022-01-03", "2025-12-29", freq="W-MON")})


def add_campaign_flags(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """1 if the campaign is live that week, else 0.

    The launch date moves by up to +/- 3 weeks from year to year (as it does in
    real life). This also helps the model tell campaigns apart from seasonality.
    """
    for name, start, end, _, _ in CAMPAIGNS:
        flag = np.zeros(len(df), dtype=int)
        for year in df["week"].dt.year.unique():
            shift = pd.Timedelta(weeks=int(rng.integers(-3, 4)))
            s = pd.Timestamp(f"{year}-{start}") + shift
            e = pd.Timestamp(f"{year}-{end}") + shift
            flag |= ((df["week"] >= s) & (df["week"] <= e)).to_numpy().astype(int)
        df[name] = flag
    return df


def add_spend(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate a realistic media plan: always-on base + campaign bursts + noise."""
    n = len(df)
    years = df["week"].dt.year.to_numpy()
    for ch in CHANNELS:
        multiplier = np.ones(n)
        for name, _, _, boosted, boost in CAMPAIGNS:
            if ch in boosted:
                # the size of a campaign burst differs a bit from year to year
                # (and now and then a channel sits a campaign out)
                yearly = {y: (boost - 1) * rng.uniform(0.6, 1.4) * (rng.random() < 0.8)
                          for y in np.unique(years)}
                multiplier += np.array([yearly[y] for y in years]) * df[name].to_numpy()

        if ch == "tv":
            # TV is bought in "flights": some weeks on air, some weeks dark
            base = (rng.random(n) < 0.7).astype(float)
            base[multiplier > 1] = 1.0  # always on air during campaigns
        elif ch in ("radio", "ooh"):
            base = (rng.random(n) < 0.8).astype(float)
        else:
            base = np.ones(n)  # always-on digital channels

        spend = base * multiplier * rng.lognormal(0, 0.45, n)  # week-to-week variation
        df[ch] = (spend / spend.mean() * TRUE_PARAMS[ch]["mean_spend"]).round(1)
    return df


def add_creatives(df: pd.DataFrame) -> pd.DataFrame:
    """Which TV ad is in rotation each week, and its pre-test score."""
    rotation = np.minimum(np.arange(len(df)) // 26, len(CREATIVES) - 1)
    df["tv_creative"] = [CREATIVES[i][0] for i in rotation]
    df["tv_creative_style"] = [CREATIVES[i][1] for i in rotation]
    df["tv_creative_score"] = [CREATIVES[i][2] for i in rotation]
    return df


def holiday_flag(weeks: pd.Series) -> np.ndarray:
    """1 in holiday weeks, when fewer people open accounts."""
    m, d = weeks.dt.month, weeks.dt.day
    return (((m == 10) & (d >= 7) & (d <= 14))        # Canadian Thanksgiving
            | ((m == 11) & (d >= 21) & (d <= 28))     # US Thanksgiving
            | ((m == 12) & (d >= 22))                 # Christmas / Boxing Day
            | ((m == 1) & (d <= 7))).astype(int).to_numpy()  # New Year


def add_controls(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Non-marketing drivers of new accounts."""
    # Bank of Canada policy rate (public data, monthly -> weekly)
    rates = pd.read_csv(DATA_DIR / "boc_policy_rate_monthly.csv")
    df["interest_rate"] = df["week"].dt.strftime("%Y-%m").map(dict(zip(rates["month"], rates["policy_rate"])))

    df["holiday_week"] = holiday_flag(df["week"])

    # Competitor promotion intensity (0 = quiet, 1 = very aggressive sign-up bonuses)
    comp = np.clip(rng.normal(0.25, 0.08, len(df)), 0, 1)
    for start in rng.choice(np.arange(5, len(df) - 8), size=8, replace=False):
        comp[start:start + 6] += 0.5
    df["competitor_promo_index"] = np.clip(comp, 0, 1).round(2)
    return df


def add_weather(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Severe-weather days per week: snowstorms and extreme cold in winter, heavy rain and
    heat waves in summer (synthetic, shaped like Toronto / US north-east weather)."""
    woy = df["week"].dt.isocalendar().week.to_numpy().astype(int)
    winter = np.clip(np.cos(2 * np.pi * (woy - 4) / 52), 0, None)          # peaks late January
    summer = np.clip(np.cos(2 * np.pi * (woy - 30) / 52), 0, None) * 0.35  # small summer bump
    df["severe_weather_days"] = np.clip(rng.poisson(0.2 + 2.2 * winter + summer), 0, 7)
    return df


def simulate_brand(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Brand consideration = base + slow-building effect of brand media + survey noise."""
    creative_mult = df["tv_creative_score"].to_numpy() / 3.5   # better creative works harder
    true_cons = np.full(len(df), BASE_CONSIDERATION)
    true_cons -= 1.5 * (df["competitor_promo_index"].to_numpy() - 0.25)  # rivals steal some attention
    for ch, p in BRAND_PARAMS.items():
        spend = df[ch].to_numpy() * (creative_mult if ch == "tv" else 1)
        ad = geometric_adstock(spend, p["decay"])
        pts = p["max_points"] * hill_saturation(ad, p["half_sat"] * TRUE_PARAMS[ch]["mean_spend"], p["shape"])
        df[f"_true_brand_{ch}"] = pts
        true_cons += pts
    df["_true_consideration"] = true_cons
    df["brand_consideration"] = (true_cons + rng.normal(0, SURVEY_NOISE, len(df))).round(1)
    return df


def simulate_kpi(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """new_accounts = baseline + seasonality + controls + brand halo + direct media + noise."""
    t = np.arange(len(df))
    woy = df["week"].dt.isocalendar().week.to_numpy().astype(int)
    season = (1500 * np.cos(2 * np.pi * (woy - 10) / 52)     # spring peak (tax time, home buying)
              + 700 * np.cos(4 * np.pi * (woy - 36) / 52))   # September bump (students, moving)
    baseline = 17000 + 12 * t
    controls = (season
                - 500 * (df["interest_rate"].to_numpy() - 3.0)   # higher rates -> fewer mortgages/loans
                - 2500 * df["holiday_week"].to_numpy()
                - 3000 * df["competitor_promo_index"].to_numpy())
    brand_halo = ACCOUNTS_PER_POINT * (df["_true_consideration"].to_numpy() - BASE_CONSIDERATION)

    creative_mult = df["tv_creative_score"].to_numpy() / 3.5
    direct = np.zeros(len(df))
    for ch in CHANNELS:
        p = TRUE_PARAMS[ch]
        spend = df[ch].to_numpy() * (creative_mult if ch == "tv" else 1)
        effect = p["max_effect"] * hill_saturation(geometric_adstock(spend, p["decay"]),
                                                   p["half_sat"] * p["mean_spend"], p["shape"])
        df[f"_true_direct_{ch}"] = effect
        direct += effect

    noise = rng.normal(0, 150, len(df))
    df["new_accounts"] = np.round(baseline + controls + brand_halo + direct + noise).astype(int)
    return df


PUBLIC_COLS = (["week", "new_accounts", "brand_consideration"] + CHANNELS
               + ["tv_creative", "tv_creative_style", "tv_creative_score"]
               + [c[0] for c in CAMPAIGNS]
               + ["interest_rate", "holiday_week", "competitor_promo_index", "severe_weather_days",
                  "new_deposits_m"])


def build(seed: int = SEED):
    """Simulate one 'world'. Returns (public data, answer key)."""
    rng = np.random.default_rng(seed)
    df = make_calendar()
    df = add_campaign_flags(df, rng)
    df = add_spend(df, rng)
    df = add_creatives(df)
    df = add_controls(df, rng)
    df = simulate_brand(df, rng)
    df = simulate_kpi(df, rng)
    # New data sources use their own random stream, so the original data stays the same
    extra = np.random.default_rng(seed + 1000)
    df = add_weather(df, extra)
    df["new_accounts"] -= ACCOUNTS_PER_STORM_DAY * df["severe_weather_days"]
    df["new_deposits_m"] = (df["new_accounts"] * AVG_DEPOSIT * extra.lognormal(0, 0.08, len(df)) / 1e6).round(2)
    df.attrs["tracker"] = brand_tracker(df, extra)

    # The hidden "answer key", used only to check the model
    truth = pd.DataFrame({"channel": CHANNELS})
    truth["true_direct_per_week"] = [df[f"_true_direct_{c}"].mean() for c in CHANNELS]
    truth["true_brand_per_week"] = [
        ACCOUNTS_PER_POINT * df[f"_true_brand_{c}"].mean() if c in BRAND_PARAMS else 0.0 for c in CHANNELS]
    truth["true_total_per_week"] = truth["true_direct_per_week"] + truth["true_brand_per_week"]
    public = df[PUBLIC_COLS].copy()
    public.attrs["tracker"] = df.attrs["tracker"]
    return public, truth


def brand_tracker(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Monthly brand funnel from a (synthetic) third-party survey of TRACKER_SAMPLE adults.

    Awareness moves with brand media, consideration is the same true level as the weekly
    tracker, and preference is a share of those considering. Each number carries the
    sampling error of a survey of that size.
    """
    month = df["week"].dt.to_period("M")
    brand_pts = df[[f"_true_brand_{c}" for c in BRAND_PARAMS]].sum(axis=1)
    m = pd.DataFrame({"awareness": 62 + 1.6 * brand_pts, "consideration": df["_true_consideration"],
                      "preference": 0.42 * df["_true_consideration"]}).groupby(month).mean()
    for col in m:
        p = m[col] / 100
        m[col] = (100 * (p + rng.normal(0, 1, len(m)) * np.sqrt(p * (1 - p) / TRACKER_SAMPLE))).round(1)
    m.insert(0, "month", m.index.astype(str))
    m["sample_size"] = TRACKER_SAMPLE
    return m.reset_index(drop=True)


def main() -> None:
    data, truth = build(SEED)
    data.attrs.get("tracker", pd.DataFrame()).to_csv(DATA_DIR / "brand_tracker_monthly.csv", index=False)
    data.to_csv(DATA_DIR / "bank_mmm_weekly.csv", index=False)   # what an analyst would receive
    truth.to_csv(DATA_DIR / "true_parameters.csv", index=False)  # the answer key
    print(f"Saved {len(data)} weeks to {DATA_DIR / 'bank_mmm_weekly.csv'}")
    print(truth.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
