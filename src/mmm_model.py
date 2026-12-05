"""
mmm_model.py
============
A small, transparent Marketing Mix Model (MMM) written with plain numpy/scipy,
so that every step can be read and understood.

The model has TWO linked equations (a simple "nested" MMM):

  (A) Brand equation   brand_consideration = base + Σ brand-media effects (slow, long memory)
  (B) Sales equation   new_accounts = baseline + seasonality + outside factors
                                      + k × brand_consideration          <- brand halo
                                      + Σ direct media effects (fast, short memory)

So every channel can earn credit in two ways:
  * SHORT-TERM: people see an ad and open an account within days or weeks.
  * LONG-TERM : the ad makes MNB more "mentally available" (higher consideration),
                which keeps lifting accounts for months.

Two key marketing ideas are built in for every channel:
  1. ADSTOCK (carry-over / memory): this week's ad still works next week.
  2. SATURATION (diminishing returns): the 10th $100K works less hard than the 1st.

After transforming spend this way, each equation is a linear regression
(econometrics). Media effects are forced to be >= 0, because advertising should
not *destroy* accounts.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

# ---------------------------------------------------------------------------
# Names used everywhere in the project
# ---------------------------------------------------------------------------
# The 12 channels a large Canadian retail bank typically buys
CHANNELS = ["tv", "online_video", "sponsorships", "ooh", "radio", "paid_search", "social", "display",
            "affiliates", "email", "direct_mail", "branch_promos"]
CHANNEL_LABELS = {
    "tv": "TV", "online_video": "Online Video / CTV", "sponsorships": "Sports Sponsorships", "ooh": "Out-of-Home",
    "radio": "Radio & Audio", "paid_search": "Paid Search", "social": "Social Media", "display": "Online Display",
    "affiliates": "Affiliates & Comparison Sites", "email": "Email / CRM", "direct_mail": "Direct Mail",
    "branch_promos": "Branch Promotions",
}
# Channel families: used to colour charts (8+ channels can't each get a distinct, readable colour)
CHANNEL_FAMILY = {
    "tv": "Brand & reach", "online_video": "Brand & reach", "sponsorships": "Brand & reach", "ooh": "Brand & reach",
    "radio": "Brand & reach", "paid_search": "Digital performance", "social": "Digital performance",
    "display": "Digital performance", "affiliates": "Digital performance", "email": "Direct & CRM",
    "direct_mail": "Direct & CRM", "branch_promos": "Branch",
}
BRAND_CHANNELS = ["tv", "online_video", "sponsorships", "ooh", "social", "radio"]  # may build brand consideration
OUTSIDE_FACTORS = {"interest_rate": "Interest rates", "holiday_week": "Holidays",
                   "competitor_promo_index": "Competitor promos", "severe_weather_days": "Weather",
                   "covid_restrictions": "COVID-19 restrictions", "consumer_confidence": "Consumer confidence",
                   "competitor_media_m": "Competitor advertising"}
# Our own pricing levers: the sign-up bonus gets a saturation curve like a channel, the rate premium is linear
PRICE_LEVERS = {"signup_bonus": "Sign-up bonus", "savings_rate_premium": "Savings rate premium"}
BRAND_CONTROLS = ["competitor_promo_index", "competitor_media_m"]  # rivals' activity also moves consideration

# Business lines beyond personal banking: KPI column -> (business line, unit, fictional sub-brand)
BUSINESS_LINES = {
    "new_accounts": ("Personal Banking", "new accounts", "Maplecrest Personal Banking"),
    "new_business_accounts": ("Business Banking", "new small-business accounts", "Maplecrest Business"),
    "new_investing_clients": ("Wealth: Direct Investing", "new investing clients", "Maplecrest Direct Investing"),
    "new_insurance_policies": ("Insurance", "new policies", "Maplecrest Insurance"),
}
LINE_FACTORS = {"market_index": "Stock market"}  # outside factors that matter only to some lines

# Grids of candidate values we try for each channel (a simple "grid search")
SHORT_DECAYS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
BRAND_DECAYS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
HALF_SATS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]     # multiples of the channel's average spend
SHAPES = [1.0, 1.5, 2.0]


# ---------------------------------------------------------------------------
# 1. The two media transformations
# ---------------------------------------------------------------------------
def geometric_adstock(spend, decay: float) -> np.ndarray:
    """Carry-over effect.

    adstock[t] = spend[t] + decay * adstock[t-1], then scaled by (1 - decay)
    so that a constant spend of X produces (in the long run) an adstock of X.
    """
    out = np.zeros(len(spend), dtype=float)
    carry = 0.0
    for t, x in enumerate(spend):
        carry = x + decay * carry
        out[t] = carry
    return out * (1 - decay)


def hill_saturation(x, half_sat: float, shape: float) -> np.ndarray:
    """Diminishing returns. Returns a value between 0 and 1.

    * half_sat: the spend where the channel reaches 50% of its maximum effect
    * shape:    1 = smooth curve, >1 = S-curve (needs some spend before it "kicks in")
    """
    x = np.maximum(np.asarray(x, dtype=float), 0)
    return x**shape / (x**shape + half_sat**shape)


def media_inputs(df: pd.DataFrame, use_creative: bool = True) -> pd.DataFrame:
    """Spend per channel. TV is weighted by creative quality: a 4.5-star ad gets
    more 'effective' TV than a 2-star ad for the same dollars."""
    m = df[CHANNELS].astype(float).copy()
    if use_creative:
        m["tv"] = df["tv"] * df["tv_creative_score"] / df["tv_creative_score"].mean()
    return m


def time_features(weeks: pd.Series, start: pd.Timestamp, seasonal: bool = True) -> pd.DataFrame:
    """Trend + seasonality (Fourier terms = smooth yearly waves)."""
    t = ((pd.Series(weeks) - start).dt.days / 7).to_numpy()
    feats = {"trend": t}
    if seasonal:
        for k in (1, 2):
            feats[f"season_sin{k}"] = np.sin(2 * np.pi * k * t / 52.18)
            feats[f"season_cos{k}"] = np.cos(2 * np.pi * k * t / 52.18)
    return pd.DataFrame(feats)


# ---------------------------------------------------------------------------
# 2. One regression "stage" with adstock + saturation grid search
# ---------------------------------------------------------------------------
@dataclass
class Stage:
    media_params: dict      # {channel: {decay, half_sat, shape, half_sat_abs}}
    coefs: pd.Series        # intercept + one coefficient per column
    X: pd.DataFrame         # transformed inputs (for decomposition)
    fitted: np.ndarray

    def response(self, ch: str, weekly_spend) -> np.ndarray:
        """Long-run effect of spending `weekly_spend` every week."""
        p = self.media_params[ch]
        return self.coefs[ch] * hill_saturation(weekly_spend, p["half_sat_abs"], p["shape"])


def _regress(X: pd.DataFrame, y: np.ndarray, positive: list):
    """Least squares with an intercept; columns in `positive` must have coef >= 0."""
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    lower = np.array([-np.inf] + [0.0 if c in positive else -np.inf for c in X.columns])
    beta = lsq_linear(A, y, bounds=(lower, np.full(A.shape[1], np.inf))).x
    return beta, A @ beta


def _media_matrix(spend: pd.DataFrame, params: dict) -> pd.DataFrame:
    return pd.DataFrame({ch: hill_saturation(geometric_adstock(spend[ch].to_numpy(), p["decay"]),
                                             p["half_sat_abs"], p["shape"])
                         for ch, p in params.items()})


def fit_stage(y, spend: pd.DataFrame, controls: pd.DataFrame, decays, positive_controls=(),
              n_rounds: int = 2, fit_rows=None, scale=None) -> Stage:
    """Find each channel's adstock/saturation settings, then run the regression.

    "Coordinate search": start with middle-of-the-road guesses, then improve one
    channel at a time (keeping the others fixed) and keep whatever lowers the error.
    `fit_rows` lets us fit on part of the data (for the hold-out test).
    `scale` overrides the level that half-saturation candidates are multiples of (default: the
    input's average), e.g. the typical offer size for an input that is zero most weeks.
    """
    rows = slice(None) if fit_rows is None else slice(0, fit_rows)
    y_fit = np.asarray(y, float)[rows]
    means = spend.mean().copy()
    for ch, level in (scale or {}).items():
        means[ch] = level
    positive = list(spend.columns) + list(positive_controls)

    def make(ch, decay, hs, shape):
        return dict(decay=decay, half_sat=hs, shape=shape, half_sat_abs=hs * means[ch])

    def sse(prm):
        X = pd.concat([controls, _media_matrix(spend, prm)], axis=1).iloc[rows]
        _, pred = _regress(X, y_fit, positive)
        return float(np.sum((y_fit - pred) ** 2))

    params = {ch: make(ch, decays[len(decays) // 2], 1.0, 1.0) for ch in spend.columns}
    best = sse(params)
    for _ in range(n_rounds):
        for ch in spend.columns:
            for decay, hs, shape in product(decays, HALF_SATS, SHAPES):
                trial = {**params, ch: make(ch, decay, hs, shape)}
                err = sse(trial)
                if err < best:
                    best, params = err, trial

    X = pd.concat([controls, _media_matrix(spend, params)], axis=1)
    beta, _ = _regress(X.iloc[rows], y_fit, positive)
    coefs = pd.Series(beta, index=["intercept"] + list(X.columns))
    fitted = coefs["intercept"] + X.to_numpy() @ coefs.drop("intercept").to_numpy()
    return Stage(params, coefs, X, fitted)


def error_metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    r2 = 1 - np.sum((actual - pred) ** 2) / np.sum((actual - actual.mean()) ** 2)
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    return {"r2": float(r2), "mape": float(mape)}


# ---------------------------------------------------------------------------
# 3. The full two-stage bank model
# ---------------------------------------------------------------------------
@dataclass
class BankMMM:
    data: pd.DataFrame
    brand: Stage            # stage A: brand consideration
    sales: Stage            # stage B: new accounts
    use_creative: bool
    metrics: dict
    kpi: str = "new_accounts"        # which business line's KPI the sales equation explains
    extra_controls: tuple = ()       # line-specific outside factors (see LINE_FACTORS)
    pricing: bool = True             # does the sales equation include our bonus and rate premium?

    @property
    def factors(self) -> dict:
        """Outside factors in this model: {column: label}."""
        return {**OUTSIDE_FACTORS, **{c: LINE_FACTORS[c] for c in self.extra_controls}}

    # -- helpers ---------------------------------------------------------------
    @property
    def k_brand(self) -> float:
        """Extra accounts per week for every +1 point of brand consideration."""
        return float(self.sales.coefs["brand_consideration"])

    def brand_controls_X(self) -> pd.DataFrame:
        return pd.DataFrame({c: self.data[c].to_numpy(float) for c in BRAND_CONTROLS})

    def bonus_response(self, bonus) -> np.ndarray:
        """Extra accounts per week while a sign-up bonus of `bonus` ($) is on offer."""
        return self.sales.response("signup_bonus", np.asarray(bonus, float))

    def creative_factor(self, score: float | None) -> float:
        if not self.use_creative or score is None:
            return 1.0
        return score / self.data["tv_creative_score"].mean()

    def weekly_response(self, ch: str, weekly_spend, creative_score=None, part: str = "total"):
        """Long-run new accounts per week from spending `weekly_spend` ($K) every week.

        part = "short" (direct only), "long" (via brand consideration) or "total".
        """
        s = np.asarray(weekly_spend, float) * (self.creative_factor(creative_score) if ch == "tv" else 1)
        short = self.sales.response(ch, s)
        long = self.k_brand * self.brand.response(ch, s) if ch in BRAND_CHANNELS else 0 * s
        return {"short": short, "long": long, "total": short + long}[part]

    # -- decomposition -------------------------------------------------------
    def contributions(self) -> pd.DataFrame:
        """Weekly new accounts explained by each driver.

        Media columns = short-term effect + long-term (brand) effect.
        'Baseline' = everything that is not media: brand equity built before
        2022, trend, seasonality and the average level of outside factors.
        """
        Xs, cs = self.sales.X, self.sales.coefs
        out = pd.DataFrame({"week": self.data["week"].to_numpy()})
        total_media = np.zeros(len(Xs))
        for ch in CHANNELS:
            short = Xs[ch].to_numpy() * cs[ch]
            long = (self.k_brand * self.brand.X[ch].to_numpy() * self.brand.coefs[ch]
                    if ch in BRAND_CHANNELS else np.zeros(len(Xs)))
            out[f"short::{ch}"] = short
            out[f"long::{ch}"] = long
            out[CHANNEL_LABELS[ch]] = short + long
            total_media += short + long
        bX, bc = self.brand_controls_X(), self.brand.coefs
        for col, label in self.factors.items():
            out[label] = (Xs[col] - Xs[col].mean()).to_numpy() * cs[col]
            if col in BRAND_CONTROLS:  # rivals also act through consideration: count that path too
                out[label] += self.k_brand * (bX[col] - bX[col].mean()).to_numpy() * bc[col]
        outside = out[list(self.factors.values())].sum(axis=1).to_numpy()
        levers = PRICE_LEVERS if self.pricing else {}
        for col, label in levers.items():  # measured against no bonus and no rate premium
            out[label] = Xs[col].to_numpy() * cs[col]
        pricing = out[list(levers.values())].sum(axis=1).to_numpy() if levers else 0.0
        out["Baseline"] = self.sales.fitted - total_media - outside - pricing
        return out

    def current_spend(self, weeks: int = 52) -> dict:
        """'Today's plan': average weekly spend per channel over the last year ($K)."""
        return {ch: float(self.data[ch].iloc[-weeks:].mean()) for ch in CHANNELS}

    # -- ROI -----------------------------------------------------------------
    def roi_table(self, value_per_account: float) -> pd.DataFrame:
        """ROI = revenue generated / money spent.

        * Short-term ROI only counts accounts opened within a few weeks of the ad.
        * Total ROI also counts the long-term brand effect.
        * mROI (marginal) = return on the NEXT dollar at today's spend level.
          Budget should move towards the channels with the highest mROI.

        For a business-line model, "accounts" means units of that line's KPI (self.kpi, e.g.
        new policies) and `value_per_account` must be the value of one such unit.
        """
        c = self.contributions()
        today = self.current_spend()
        rows = []
        for ch in CHANNELS:
            spend_k = self.data[ch].sum()
            short, long = c[f"short::{ch}"].sum(), c[f"long::{ch}"].sum()
            avg = today[ch]  # marginal ROI at TODAY's spend level
            step = avg * 0.01
            extra = self.weekly_response(ch, avg + step) - self.weekly_response(ch, avg)
            rows.append({
                "channel": CHANNEL_LABELS[ch], "key": ch, "spend_$M": spend_k / 1000,
                "short_accounts": short, "long_accounts": long, "accounts": short + long,
                "cost_per_account_$": spend_k * 1000 / (short + long) if short + long > 1 else np.nan,
                "revenue_$M": (short + long) * value_per_account / 1e6,
                "ROI_short": short * value_per_account / 1000 / spend_k,
                "ROI": (short + long) * value_per_account / 1000 / spend_k,
                "mROI": float(extra * value_per_account / 1000 / step),
            })
        return pd.DataFrame(rows)


def build_inputs(df: pd.DataFrame, use_creative: bool = True, extra_controls=(), pricing: bool = True):
    """Prepare everything the two regressions need."""
    start = df["week"].min()
    spend = media_inputs(df, use_creative)
    # Survey trackers are noisy, so we smooth the brand tracker over 5 weeks
    cons_smooth = df["brand_consideration"].rolling(5, center=True, min_periods=1).mean().to_numpy()
    brand_controls = pd.DataFrame({c: df[c].to_numpy() for c in BRAND_CONTROLS})
    sales_controls = time_features(df["week"], start)
    for col in [*OUTSIDE_FACTORS, *extra_controls, *(["savings_rate_premium"] if pricing else [])]:
        sales_controls[col] = df[col].to_numpy()
    sales_controls["brand_consideration"] = cons_smooth
    return spend, cons_smooth, brand_controls, sales_controls


def fit_bank_mmm(df: pd.DataFrame, use_creative: bool = True, fit_rows=None,
                 kpi: str = "new_accounts", extra_controls=(), pricing: bool | None = None) -> BankMMM:
    """Fit the two-stage model. `kpi` picks the business line's KPI column (default:
    new personal accounts); `extra_controls` adds line-specific outside factors.
    `pricing` adds our sign-up bonus and savings-rate premium; by default only for personal
    accounts, the product they are offered on."""
    df = df.reset_index(drop=True)
    extra_controls = tuple(extra_controls)
    pricing = (kpi == "new_accounts") if pricing is None else pricing
    spend, cons_smooth, brand_controls, sales_controls = build_inputs(df, use_creative, extra_controls, pricing)
    brand = fit_stage(cons_smooth, spend[BRAND_CHANNELS], brand_controls, BRAND_DECAYS, fit_rows=fit_rows)
    # Use the brand model's prediction of consideration (not the raw survey) in the
    # sales model: survey noise would otherwise make the brand effect look smaller
    # than it is ("attenuation bias"), a classic trap with tracking data.
    sales_controls["brand_consideration"] = brand.fitted
    # the sign-up bonus is fitted like a channel (carry-over + diminishing returns), in the sales equation only
    # (its half-saturation candidates are multiples of the typical offer, not of the all-week average)
    sales_inputs, scale = spend, None
    if pricing:
        bonus = df["signup_bonus"].to_numpy(float)
        sales_inputs = spend.assign(signup_bonus=bonus)
        scale = {"signup_bonus": float(bonus[bonus > 0].mean()) if (bonus > 0).any() else 1.0}
    sales = fit_stage(df[kpi], sales_inputs, sales_controls, SHORT_DECAYS,
                      positive_controls=["brand_consideration"], fit_rows=fit_rows, scale=scale)
    n = len(df) if fit_rows is None else fit_rows
    metrics = {
        "sales_fit": error_metrics(df[kpi][:n], sales.fitted[:n]),
        "brand_fit": error_metrics(cons_smooth[:n], brand.fitted[:n]),
    }
    if fit_rows is not None:  # hold-out performance on the weeks the model never saw
        metrics["sales_test"] = error_metrics(df[kpi][n:], sales.fitted[n:])
    return BankMMM(df, brand, sales, use_creative, metrics, kpi, extra_controls, pricing)


# ---------------------------------------------------------------------------
# 4. Response curves, budget what-if, optimisation and forecast
# ---------------------------------------------------------------------------
def response_curves(m: BankMMM, value_per_account: float, max_multiple: float = 3.0) -> pd.DataFrame:
    rows = []
    for ch in CHANNELS:
        avg = m.current_spend()[ch]
        grid = np.linspace(0, avg * max_multiple, 60)
        rev = m.weekly_response(ch, grid) * value_per_account / 1000
        rows += [{"channel": CHANNEL_LABELS[ch], "key": ch, "weekly_spend_$K": s,
                  "weekly_revenue_$K": r} for s, r in zip(grid, rev)]
    return pd.DataFrame(rows)


def plan_outcome(m: BankMMM, weekly_plan: dict, value_per_account: float, creative_score=None) -> pd.DataFrame:
    """Expected long-run weekly accounts / revenue for a weekly spend plan ($K per channel)."""
    rows = []
    for ch in CHANNELS:
        short = float(m.weekly_response(ch, weekly_plan[ch], creative_score, "short"))
        long = float(m.weekly_response(ch, weekly_plan[ch], creative_score, "long"))
        rows.append({"channel": CHANNEL_LABELS[ch], "key": ch, "weekly_spend_$K": weekly_plan[ch],
                     "short_accounts": short, "long_accounts": long, "weekly_accounts": short + long,
                     "weekly_revenue_$K": (short + long) * value_per_account / 1000})
    return pd.DataFrame(rows)


def optimise_budget(m: BankMMM, total_weekly_budget: float, max_change: float = 0.5,
                    creative_score=None, hold=()) -> dict:
    """Split a fixed weekly budget to get the most new accounts (short + long term).

    Each channel may move at most +/- `max_change` (50%) from today's spend,
    which keeps the recommendation realistic (no channel is switched off).
    Channels listed in `hold` stay at today's spend (e.g. until a test confirms them).
    """
    today = m.current_spend()
    current = np.array([today[ch] for ch in CHANNELS])
    lo, hi = current * (1 - max_change), current * (1 + max_change)
    for i, ch in enumerate(CHANNELS):
        if ch in hold:
            lo[i] = hi[i] = current[i]
    if not lo.sum() - 1e-6 <= total_weekly_budget <= hi.sum() + 1e-6:
        raise ValueError(f"A weekly budget of {total_weekly_budget:,.0f}K cannot be reached with these limits "
                         f"(possible range {lo.sum():,.0f}K to {hi.sum():,.0f}K).")

    def neg_accounts(x):
        return -sum(float(m.weekly_response(ch, x[i], creative_score)) for i, ch in enumerate(CHANNELS))

    x0 = np.clip(current * total_weekly_budget / current.sum(), lo, hi)
    sol = minimize(neg_accounts, x0, bounds=list(zip(lo, hi)), method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda x: x.sum() - total_weekly_budget}])
    if not sol.success or abs(sol.x.sum() - total_weekly_budget) > 1e-3 * total_weekly_budget:
        raise RuntimeError(f"Budget optimiser did not converge: {sol.message}")
    return dict(zip(CHANNELS, sol.x))


def forecast_next_year(m: BankMMM, weekly_plan: dict, creative_score=None, weeks: int = 52) -> pd.DataFrame:
    """Week-by-week forecast for the next year (in units of m.kpi; "accounts" for the main model).

    * Spend: next year repeats last year's weekly pattern (same campaign timing and
      flighting), scaled so each channel's average matches `weekly_plan`.
    * TV creative: the chosen pre-test score (default: average).
    * Outside factors: interest rate stays at its latest value, competitors behave
      like last quarter, holidays follow the calendar, weather is a typical year,
      no COVID restrictions, consumer confidence stays at last quarter's level; rivals' advertising,
      the sign-up bonus and the rate premium repeat last year's pattern.
    * Adstock carries over from the last weeks of history, so there is no jump.
    """
    from generate_data import holiday_flag  # same holiday calendar as the history

    hist = m.data
    if not 1 <= weeks <= len(hist):
        raise ValueError(f"weeks must be between 1 and {len(hist)} (the forecast reuses that much history as its calendar)")
    fut = hist.iloc[-weeks:].copy().reset_index(drop=True)
    fut["week"] = pd.Series(pd.date_range(hist["week"].max() + pd.Timedelta(weeks=1), periods=weeks, freq="W-MON"))
    for ch in CHANNELS:
        fut[ch] = fut[ch] * weekly_plan[ch] / fut[ch].mean()
    if creative_score is not None:
        fut["tv_creative_score"] = creative_score
    fut["interest_rate"] = hist["interest_rate"].iloc[-1]
    fut["competitor_promo_index"] = hist["competitor_promo_index"].iloc[-13:].mean()
    fut["covid_restrictions"] = 0.0
    fut["consumer_confidence"] = hist["consumer_confidence"].iloc[-13:].mean()
    fut["holiday_week"] = holiday_flag(fut["week"])
    if "market_index" in fut:
        fut["market_index"] = hist["market_index"].iloc[-13:].mean()  # markets stay at last quarter's level
    # weather: a typical year (average severe-weather days for that week of the year)
    woy = lambda w: w.dt.isocalendar().week.astype(int).clip(upper=52)  # noqa: E731
    typical = hist.groupby(woy(hist["week"]))["severe_weather_days"].mean()
    fut["severe_weather_days"] = woy(fut["week"]).map(typical).to_numpy()
    both = pd.concat([hist, fut], ignore_index=True)

    # media inputs (TV weighted by creative score relative to the HISTORICAL average)
    spend = both[CHANNELS + (["signup_bonus"] if m.pricing else [])].astype(float).copy()
    if m.use_creative:
        spend["tv"] = both["tv"] * both["tv_creative_score"] / hist["tv_creative_score"].mean()

    # stage A: brand consideration
    bX = _media_matrix(spend[BRAND_CHANNELS], m.brand.media_params)
    bc = m.brand.coefs
    cons = bc["intercept"] + both[BRAND_CONTROLS].to_numpy() @ bc[BRAND_CONTROLS].to_numpy() \
        + bX.to_numpy() @ bc[BRAND_CHANNELS].to_numpy()

    # stage B: new accounts
    X = time_features(both["week"], hist["week"].min())
    for col in [*m.factors, *(["savings_rate_premium"] if m.pricing else [])]:
        X[col] = both[col].to_numpy()
    X["brand_consideration"] = cons
    X = pd.concat([X, _media_matrix(spend, m.sales.media_params)], axis=1)
    cs = m.sales.coefs
    pred = cs["intercept"] + X[cs.index[1:]].to_numpy() @ cs.iloc[1:].to_numpy()
    return pd.DataFrame({"week": fut["week"], "forecast_accounts": pred[-weeks:]})


def reallocation_flows(current: dict, plan: dict, min_move: float = 1e-6) -> pd.DataFrame:
    """Turn two plans into "take $X from channel A and give it to channel B" moves.

    Budget freed from the channels that are cut is shared out across the channels that
    grow, in proportion to how much each one grows ($K per week). With a fixed total
    budget the cuts and the increases add up to the same amount, so every channel's
    flows add up to its full change.
    """
    delta = {ch: plan[ch] - current[ch] for ch in CHANNELS}
    cuts = {ch: -d for ch, d in delta.items() if d < -min_move}
    grows = {ch: d for ch, d in delta.items() if d > min_move}
    total_grow = sum(grows.values())
    total_cut = sum(cuts.values())
    rows = []
    for c, cut in cuts.items():
        for g, grow in grows.items():
            # scale so each cut channel gives its full cut and each growing channel gets its full rise
            rows.append({"from": c, "to": g, "weekly_$K": cut * grow / total_grow if total_cut >= total_grow
                         else grow * cut / total_cut})
    return pd.DataFrame(rows, columns=["from", "to", "weekly_$K"])


def revenue_impact_forecast(m: BankMMM, plan: dict, value_per_account: float, creative_score=None,
                            weeks: int = 52) -> dict:
    """Forecast next year's accounts and revenue under today's plan and under `plan`.

    Both stages of the model add up channel by channel, so the difference between the
    two forecasts can be split exactly into one piece per channel (the "waterfall").
    Returns the two weekly forecasts and the per-channel change in accounts.
    """
    current = m.current_spend()
    base = forecast_next_year(m, current, creative_score, weeks)
    new = forecast_next_year(m, plan, creative_score, weeks)
    by_channel = {}
    for ch in CHANNELS:
        one = dict(current, **{ch: plan[ch]})
        by_channel[ch] = float((forecast_next_year(m, one, creative_score, weeks).forecast_accounts
                                - base.forecast_accounts).sum())
    weekly = pd.DataFrame({"week": base["week"], "today_accounts": base["forecast_accounts"],
                           "plan_accounts": new["forecast_accounts"]})
    weekly["today_revenue_$K"] = weekly["today_accounts"] * value_per_account / 1000
    weekly["plan_revenue_$K"] = weekly["plan_accounts"] * value_per_account / 1000
    return {"weekly": weekly, "by_channel_accounts": by_channel}
