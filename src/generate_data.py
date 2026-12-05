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

What the data contains (one row per week, 9 years: Jan 2017 - Dec 2025)
------------------------------------------------------------------------
* Business KPI: ``new_accounts`` = new customer accounts opened per week
  (chequing, savings, credit cards, mortgages).
* Brand KPI: ``brand_consideration`` = % of surveyed adults who would consider
  MNB for their next bank product (a weekly brand tracker with survey noise).
* 12 marketing channels (weekly spend in $ thousands), the mix a large Canadian
  retail bank typically buys: TV, Online Video / CTV, Sports Sponsorships,
  Out-of-Home (OOH), Radio & Audio, Paid Search, Social, Online Display,
  Affiliates & Comparison Sites, Email / CRM, Direct Mail, Branch Promotions.
  Spend shifts from traditional to digital media over the nine years.
* TV creative: which ad was on air, and its pre-test score (1 to 5 stars).
* 4 campaigns that overlap in time: Tax Season, Spring Mortgage,
  Back-to-School Student Banking, Holiday Cashback Card.
* Controls (not marketing): seasonality, trend, the Bank of Canada policy rate
  (public data, see data/boc_policy_rate_monthly.csv), holidays, a
  competitor promotion index and weather (``severe_weather_days``: days in the
  week with a winter storm, extreme cold or heavy rain, which keep people away
  from branches), COVID-19 restrictions (0 to 1, shaped like Canada's lockdown
  timeline) and a consumer confidence index (100 = normal) that dips with the
  big external shocks listed in data/external_events.csv.
* Business metric: ``new_deposits_m`` = deposits brought in by the new accounts ($M).
* A separate MONTHLY brand funnel tracker (data/brand_tracker_monthly.csv), the
  kind a third-party research firm runs: aided awareness, consideration and
  preference from a survey of 1,500 adults a month.

How the "true world" works (the model does NOT see this)
---------------------------------------------------------
1. Brand media (TV, Online Video, Sports Sponsorships, OOH, Social, Radio) slowly build brand consideration.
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
    "tv":            dict(mean_spend=430, decay=0.60, half_sat=1.0, shape=2.0, max_effect=3800),
    "online_video":  dict(mean_spend=150, decay=0.40, half_sat=1.0, shape=1.5, max_effect=1300),
    "sponsorships":  dict(mean_spend=100, decay=0.60, half_sat=1.0, shape=1.0, max_effect=450),
    "ooh":           dict(mean_spend=110, decay=0.50, half_sat=1.2, shape=1.5, max_effect=600),
    "radio":         dict(mean_spend=90,  decay=0.40, half_sat=1.0, shape=1.5, max_effect=700),
    "paid_search":   dict(mean_spend=250, decay=0.10, half_sat=0.8, shape=1.0, max_effect=3500),
    "social":        dict(mean_spend=170, decay=0.30, half_sat=1.0, shape=1.5, max_effect=1400),
    "display":       dict(mean_spend=110, decay=0.20, half_sat=1.0, shape=1.0, max_effect=1100),
    "affiliates":    dict(mean_spend=60,  decay=0.10, half_sat=0.8, shape=1.0, max_effect=900),
    "email":         dict(mean_spend=30,  decay=0.10, half_sat=1.0, shape=1.0, max_effect=1100),
    "direct_mail":   dict(mean_spend=70,  decay=0.30, half_sat=1.0, shape=1.0, max_effect=750),
    "branch_promos": dict(mean_spend=80,  decay=0.20, half_sat=1.0, shape=1.0, max_effect=1000),
}

# How each channel's budget drifts from 2017 to 2025 (x at the start -> x at the end):
# the well-known shift from traditional to digital media
SPEND_DRIFT = {"tv": (1.25, 0.8), "radio": (1.3, 0.75), "direct_mail": (1.4, 0.6), "online_video": (0.4, 1.6),
               "paid_search": (0.8, 1.2), "social": (0.6, 1.4), "affiliates": (0.6, 1.4)}

# 2. TRUE long-term brand parameters: how brand media build consideration
#    max_points = the most consideration points (percentage points) a channel can add
BRAND_PARAMS = {
    "tv":           dict(decay=0.90, half_sat=1.0, shape=1.5, max_points=5.5),
    "online_video": dict(decay=0.85, half_sat=1.0, shape=1.0, max_points=1.5),
    "sponsorships": dict(decay=0.92, half_sat=1.0, shape=1.0, max_points=1.5),
    "ooh":          dict(decay=0.85, half_sat=1.0, shape=1.0, max_points=2.5),
    "social":       dict(decay=0.80, half_sat=1.0, shape=1.0, max_points=1.2),
    "radio":        dict(decay=0.80, half_sat=1.0, shape=1.0, max_points=1.0),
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
    ("Banking, Simplified",      "Rational product", 2.5),
    ("Grandma's Garden",         "Emotional story", 4.0),
    ("Rate Table",               "Rational product", 2.0),
    ("First Day of Work",        "Emotional story", 4.5),
    ("Fees Down",                "Rational product", 3.0),
    ("Home Team",                "Emotional story", 3.5),
    ("Bank From Your Couch",     "Rational product", 3.0),
    ("We're Still Here",         "Emotional story", 4.5),
    ("Open in 5 Minutes",        "Rational product", 2.5),
    ("Back Together",            "Emotional story", 4.0),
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
    ("campaign_tax_season",       "01-08", "04-15", ["paid_search", "email", "branch_promos", "affiliates"], 1.6),
    ("campaign_spring_mortgage",  "03-01", "05-31", ["tv", "paid_search", "radio", "direct_mail"], 1.7),
    ("campaign_back_to_school",   "08-01", "09-20", ["social", "display", "ooh", "online_video"], 1.9),
    ("campaign_holiday_cashback", "11-01", "12-24", ["tv", "social", "email", "ooh", "affiliates", "direct_mail"], 1.8),
]


def make_calendar() -> pd.DataFrame:
    """Weekly calendar (weeks start on Monday)."""
    df = pd.DataFrame({"week": pd.date_range("2017-01-02", "2025-12-29", freq="W-MON")})
    df["covid_restrictions"] = covid_index(df["week"])
    return df


def covid_index(weeks: pd.Series) -> np.ndarray:
    """How tight COVID-19 restrictions were (0 = none, 1 = full lockdown).

    Synthetic, but shaped like Canada's real timeline: first lockdown from mid-March 2020,
    partial reopening in summer 2020, second and third waves through spring 2021,
    Omicron in January 2022, and restrictions lifted by spring 2022.
    """
    steps = [("2020-03-16", 1.0), ("2020-06-01", 0.6), ("2020-09-15", 0.75), ("2021-06-15", 0.4),
             ("2021-12-20", 0.7), ("2022-02-14", 0.3), ("2022-04-01", 0.0)]
    out = np.zeros(len(weeks))
    for date, level in steps:
        out[(weeks >= pd.Timestamp(date)).to_numpy()] = level
    return out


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
        elif ch in ("radio", "ooh", "direct_mail"):
            base = (rng.random(n) < 0.8).astype(float)
        elif ch == "sponsorships":
            # sports sponsorships follow the hockey season (October to April), plus a summer event
            month = df["week"].dt.month.to_numpy()
            base = np.where((month >= 10) | (month <= 4), 1.0, 0.25)
        else:
            base = np.ones(n)  # always-on digital channels

        lo, hi = SPEND_DRIFT.get(ch, (1.0, 1.0))
        drift = np.linspace(lo, hi, n)
        covid = df["covid_restrictions"].to_numpy()
        cut = {"ooh": 0.75, "branch_promos": 0.9, "sponsorships": 0.6, "tv": 0.3, "radio": 0.3}.get(ch, 0.0)
        spend = base * multiplier * drift * (1 - cut * covid) * rng.lognormal(0, 0.45, n)  # week-to-week variation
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
    for start in rng.choice(np.arange(5, len(df) - 8), size=len(df) // 26, replace=False):
        comp[start:start + 6] += 0.5
    df["competitor_promo_index"] = np.clip(comp, 0, 1).round(2)

    # Consumer confidence (100 = normal): slow random drift plus the big external shocks
    conf = 100 + np.cumsum(rng.normal(0, 0.6, len(df)))
    conf -= np.linspace(0, conf[-1] - 100, len(df))  # keep the long-run level near 100
    for date, depth, recovery_weeks in CONFIDENCE_SHOCKS:
        since = ((df["week"] - pd.Timestamp(date)).dt.days / 7).to_numpy()
        conf -= np.where(since >= 0, depth * np.exp(-np.clip(since, 0, None) / recovery_weeks), 0)
    df["consumer_confidence"] = conf.round(1)
    return df


# Major external events (real dates). Shown as markers on the timeline in the app.
EXTERNAL_EVENTS = [
    ("2018-10-24", "Policy rate reaches 1.75%", "Rates", "Peak of the 2017-18 Bank of Canada hiking cycle"),
    ("2020-03-11", "COVID-19 declared a pandemic", "Health", "WHO declaration; lockdowns across Canada from mid-March"),
    ("2020-03-27", "Emergency rate cut to 0.25%", "Rates", "Third Bank of Canada cut in March 2020"),
    ("2020-12-14", "First COVID-19 vaccines in Canada", "Health", "Vaccination roll-out begins"),
    ("2022-02-24", "Russia invades Ukraine", "Geopolitics", "Energy and food prices jump"),
    ("2022-03-02", "Rate hikes begin", "Rates", "Fastest Bank of Canada hiking cycle in decades"),
    ("2022-06-01", "Inflation peaks at 8.1%", "Economy", "Canadian CPI, June 2022"),
    ("2023-07-12", "Policy rate peaks at 5.00%", "Rates", "Highest level since 2001"),
    ("2024-06-05", "First rate cut", "Rates", "Bank of Canada starts easing"),
    ("2025-03-04", "US tariffs on Canadian goods", "Trade", "Trade war hits business and consumer confidence"),
    ("2025-06-13", "Israel-Iran war", "Geopolitics", "12-day war; US strikes on 22 June; ceasefire on 24 June"),
]
def events_frame() -> pd.DataFrame:
    """The major external events as a table (also used directly by the app)."""
    return pd.DataFrame(EXTERNAL_EVENTS, columns=["date", "event", "type", "detail"]).assign(
        date=lambda d: pd.to_datetime(d["date"]))


# (date, drop in consumer confidence, recovery time in weeks) - synthetic sizes. The drop decays as
# exp(-weeks / recovery_weeks): after recovery_weeks about 63% of the drop has recovered (half after ~0.7x).
CONFIDENCE_SHOCKS = [("2020-03-16", 22, 30), ("2022-02-24", 4, 8), ("2022-06-01", 9, 20),
                     ("2025-03-04", 8, 14), ("2025-06-13", 4, 4)]


# Pricing and competitor advertising (own random stream, seed + 3000)
BONUS_MAX_ACCOUNTS = 2600   # most extra accounts per week a sign-up bonus could ever add
BONUS_HALF_SAT = 250        # bonus ($) that gets half of that
BONUS_SHAPE = 2.0
BONUS_LEVELS = [100, 150, 200, 250, 300, 350, 400, 500]  # bonus offered in each offer window ($)
ACCOUNTS_PER_RATE_POINT = 900    # each +1 point of savings-rate premium over the big-bank average
COMP_MEDIA_MEAN = 6.0            # rivals' combined advertising, $M per week on average
COMP_MEDIA_ACCOUNTS = -150       # accounts lost per week for each extra $1M of rival advertising
COMP_MEDIA_POINTS = -0.5         # consideration points lost for each extra $1M of rival advertising
PRICING_STREAM = 3001           # offset of the random stream used for pricing and competitor data


def add_pricing_and_competition(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Our 'prices' and our rivals' advertising.

    * signup_bonus: cash bonus ($) for opening a chequing account. Two 6-10 week offers a year, at
      different times and amounts each year (that variation is what lets a model read the price response).
    * savings_rate_premium: our savings rate minus the big-bank average (percentage points),
      reset every few months.
    * competitor_media_m: rivals' combined advertising ($M per week), with seasonality,
      their own campaign bursts and a COVID-19 dip.
    """
    bonus = np.zeros(len(df))
    for year_start in range(0, len(df), 52):
        for half in (0, 26):  # one offer in each half of the year, at a different time every year
            start = year_start + half + int(rng.integers(0, 18))
            bonus[start:start + int(rng.integers(6, 11))] = rng.choice(BONUS_LEVELS)
    df["signup_bonus"] = bonus

    premium = np.zeros(len(df))
    start = 0
    while start < len(df):
        length = int(rng.integers(8, 27))
        premium[start:start + length] = rng.choice([-0.2, 0.0, 0.1, 0.25, 0.4, 0.5, 0.75])
        start += length
    df["savings_rate_premium"] = premium

    woy = df["week"].dt.isocalendar().week.to_numpy().astype(int)
    comp = COMP_MEDIA_MEAN * (1 + 0.15 * np.cos(2 * np.pi * (woy - 12) / 52) + 0.1 * np.cos(4 * np.pi * (woy - 40) / 52))
    for s in rng.choice(np.arange(len(df) - 10), size=len(df) // 20, replace=False):
        comp[s:s + int(rng.integers(4, 11))] += rng.uniform(1.0, 3.0)   # a rival's campaign burst
    comp *= (1 - 0.35 * df["covid_restrictions"].to_numpy()) * rng.lognormal(0, 0.08, len(df))
    df["competitor_media_m"] = comp.round(2)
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
    true_cons += COMP_MEDIA_POINTS * (df["competitor_media_m"].to_numpy() - COMP_MEDIA_MEAN)  # ...and so do their ads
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
    baseline = 15500 + 10 * t
    controls = (season
                - 500 * (df["interest_rate"].to_numpy() - 3.0)   # higher rates -> fewer mortgages/loans
                - 2500 * df["holiday_week"].to_numpy()
                - 3000 * df["competitor_promo_index"].to_numpy()
                - 6000 * df["covid_restrictions"].to_numpy()               # branches closed or quiet
                + 90 * (df["consumer_confidence"].to_numpy() - 100)        # confident people switch banks
                + COMP_MEDIA_ACCOUNTS * (df["competitor_media_m"].to_numpy() - COMP_MEDIA_MEAN)
                + ACCOUNTS_PER_RATE_POINT * df["savings_rate_premium"].to_numpy())
    df["_true_bonus"] = BONUS_MAX_ACCOUNTS * hill_saturation(df["signup_bonus"].to_numpy(), BONUS_HALF_SAT, BONUS_SHAPE)
    controls = controls + df["_true_bonus"].to_numpy()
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


# ---------------------------------------------------------------------------
# 5. Other business lines. One brand serves several businesses, so the same media
#    (and the same brand consideration) also drive their KPIs, with different strengths.
#    max_effect: most extra units per week a channel could drive for that line
#    halo: extra units per week for every +1 point of brand consideration
#    Capital Markets and large Commercial Banking are left out on purpose: a few large,
#    relationship-driven deals a year are not something weekly media can explain.
# ---------------------------------------------------------------------------
BUSINESS_LINES = {
    "new_business_accounts": dict(
        base=1800, trend=0.8, halo=40, noise=40, covid=-500, confidence=12, market=0,
        season=[(150, 2), (120, 37)],  # January and September (new fiscal plans, back to business)
        effects={"paid_search": 260, "tv": 120, "direct_mail": 120, "social": 90, "branch_promos": 70,
                 "display": 60, "email": 60, "sponsorships": 50, "online_video": 40, "radio": 30, "ooh": 30}),
    "new_investing_clients": dict(
        base=3000, trend=1.5, halo=80, noise=70, covid=600, confidence=0, market=25,
        season=[(700, 8)],             # RRSP deadline at the start of March
        effects={"tv": 500, "paid_search": 450, "online_video": 300, "social": 200, "affiliates": 150,
                 "email": 150, "display": 100, "branch_promos": 80, "sponsorships": 60, "ooh": 60,
                 "radio": 50, "direct_mail": 40}),
    "new_insurance_policies": dict(
        base=2500, trend=0.5, halo=30, noise=60, covid=-800, confidence=0, market=0,
        season=[(350, 27)],            # summer travel insurance
        effects={"paid_search": 600, "affiliates": 400, "email": 250, "direct_mail": 200, "tv": 150,
                 "display": 120, "social": 120, "online_video": 60}),
}
# (date, drop in the market index, recovery time in weeks): synthetic, shaped like real markets
MARKET_SHOCKS = [("2018-10-01", 10, 12), ("2020-02-24", 32, 20), ("2022-01-03", 18, 45), ("2025-03-04", 9, 8)]


def add_market_index(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Stock market index (100 = average): steady growth plus a random walk and the big sell-offs."""
    level = 92 + 0.035 * np.arange(len(df)) + np.cumsum(rng.normal(0, 0.8, len(df)))
    level -= np.linspace(0, level[-1] - (92 + 0.035 * len(df)), len(df))
    for date, depth, recovery_weeks in MARKET_SHOCKS:
        since = ((df["week"] - pd.Timestamp(date)).dt.days / 7).to_numpy()
        level -= np.where(since >= 0, depth * np.exp(-np.clip(since, 0, None) / recovery_weeks), 0)
    df["market_index"] = level.round(1)
    return df


def simulate_business_lines(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Weekly KPI for each other business line. Returns the per-channel answer key."""
    t = np.arange(len(df))
    woy = df["week"].dt.isocalendar().week.to_numpy().astype(int)
    creative_mult = df["tv_creative_score"].to_numpy() / 3.5
    cons_gap = df["_true_consideration"].to_numpy() - BASE_CONSIDERATION
    truth = []
    for kpi, p in BUSINESS_LINES.items():
        season = sum(a * np.cos(2 * np.pi * (woy - peak) / 52) for a, peak in p["season"])
        y = (p["base"] + p["trend"] * t + season
             - 0.15 * p["base"] * df["holiday_week"].to_numpy()
             + p["covid"] * df["covid_restrictions"].to_numpy()
             + p["confidence"] * (df["consumer_confidence"].to_numpy() - 100)
             + p["market"] * (df["market_index"].to_numpy() - 100)
             + p["halo"] * cons_gap)
        for ch in CHANNELS:
            tp = TRUE_PARAMS[ch]
            spend = df[ch].to_numpy() * (creative_mult if ch == "tv" else 1)
            effect = p["effects"].get(ch, 0) * hill_saturation(geometric_adstock(spend, tp["decay"]),
                                                               tp["half_sat"] * tp["mean_spend"], tp["shape"])
            y = y + effect
            brand = p["halo"] * df[f"_true_brand_{ch}"].mean() if ch in BRAND_PARAMS else 0.0
            truth.append({"kpi": kpi, "channel": ch, "true_direct_per_week": effect.mean(),
                          "true_brand_per_week": brand})
        df[kpi] = np.round(y + rng.normal(0, p["noise"], len(df))).astype(int)
    out = pd.DataFrame(truth)
    out["true_total_per_week"] = out["true_direct_per_week"] + out["true_brand_per_week"]
    return out


PUBLIC_COLS = (["week", "new_accounts", "brand_consideration"] + CHANNELS
               + ["tv_creative", "tv_creative_style", "tv_creative_score"]
               + [c[0] for c in CAMPAIGNS]
               + ["interest_rate", "holiday_week", "competitor_promo_index", "severe_weather_days",
                  "covid_restrictions", "consumer_confidence", "new_deposits_m", "market_index",
                  "signup_bonus", "savings_rate_premium", "competitor_media_m"]
               + list(BUSINESS_LINES))


def build(seed: int = SEED):
    """Simulate one 'world'. Returns (public data, answer key)."""
    rng = np.random.default_rng(seed)
    df = make_calendar()
    df = add_campaign_flags(df, rng)
    df = add_spend(df, rng)
    df = add_creatives(df)
    df = add_controls(df, rng)
    # pricing and competitor advertising use their own stream, so the draws below don't shift
    df = add_pricing_and_competition(df, np.random.default_rng(seed + PRICING_STREAM))
    df = simulate_brand(df, rng)
    df = simulate_kpi(df, rng)
    # New data sources use their own random stream, so the original data stays the same
    extra = np.random.default_rng(seed + 1000)
    df = add_weather(df, extra)
    df["new_accounts"] -= ACCOUNTS_PER_STORM_DAY * df["severe_weather_days"]
    df["new_deposits_m"] = (df["new_accounts"] * AVG_DEPOSIT * extra.lognormal(0, 0.08, len(df)) / 1e6).round(2)
    df.attrs["tracker"] = brand_tracker(df, extra)
    lines_rng = np.random.default_rng(seed + 2000)  # business lines: a third, separate stream
    df = add_market_index(df, lines_rng)
    line_truth = simulate_business_lines(df, lines_rng)

    # The hidden "answer key", used only to check the model
    truth = pd.DataFrame({"channel": CHANNELS})
    truth["true_direct_per_week"] = [df[f"_true_direct_{c}"].mean() for c in CHANNELS]
    truth["true_brand_per_week"] = [
        ACCOUNTS_PER_POINT * df[f"_true_brand_{c}"].mean() if c in BRAND_PARAMS else 0.0 for c in CHANNELS]
    truth["true_total_per_week"] = truth["true_direct_per_week"] + truth["true_brand_per_week"]
    public = df[PUBLIC_COLS].copy()
    public.attrs["tracker"] = df.attrs["tracker"]
    public.attrs["line_truth"] = line_truth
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


def _write_csv(frame: pd.DataFrame, name: str) -> None:
    """Write to a temporary file first, then swap it in, so a reader never sees a half-written file."""
    tmp = DATA_DIR / f"{name}.tmp"
    frame.to_csv(tmp, index=False)
    tmp.replace(DATA_DIR / name)


def main() -> None:
    data, truth = build(SEED)
    _write_csv(data.attrs.get("tracker", pd.DataFrame()), "brand_tracker_monthly.csv")
    _write_csv(events_frame(), "external_events.csv")
    _write_csv(data, "bank_mmm_weekly.csv")                       # what an analyst would receive
    _write_csv(truth, "true_parameters.csv")                      # the answer key
    _write_csv(data.attrs["line_truth"], "true_parameters_by_line.csv")
    print(f"Saved {len(data)} weeks to {DATA_DIR / 'bank_mmm_weekly.csv'}")
    print(truth.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
