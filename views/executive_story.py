"""
executive_story.py - the results of the Maplecrest National Bank MMM, told for decision-makers.

Every chapter follows the same executive pattern:
  1. a headline that states the insight (not just the topic),
  2. one "key takeaway" box,
  3. one or two charts that prove it,
  4. detail that only appears when the "Detail level" switch asks for it.

The concepts behind it (adstock, saturation, ROI vs mROI...) are explained on the
separate "Beginner's guide to MMM" page.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from generate_data import (
    ACCOUNTS_PER_RATE_POINT, AVG_DEPOSIT, BONUS_HALF_SAT, BONUS_MAX_ACCOUNTS, COMP_MEDIA_ACCOUNTS, COMP_MEDIA_POINTS,
    events_frame,
)
from mmm_model import (
    BRAND_CHANNELS, BUSINESS_LINES, CHANNEL_FAMILY, CHANNEL_LABELS, CHANNELS, OUTSIDE_FACTORS, PRICE_LEVERS,
    forecast_next_year,
    optimise_budget, plan_outcome, reallocation_flows, response_curves, revenue_impact_forecast,
)
from ui_common import (
    ACCENT_BG, BANK, BASE_GREY, COLORS, FAMILY_COLORS, FAMILY_OF, GREY, INK, LABELS, LONG_C, PALETTE, ROOT, SHORT_C,
    half_life, load_results, show, takeaway,
)

# ---------------------------------------------------------------------------
# Model results and the headline numbers used throughout the story
# ---------------------------------------------------------------------------
R = load_results()
model = R["main"]
df = model.data
avg_spend = model.current_spend()  # "today" = average weekly spend over the last 52 weeks
weekly_budget = sum(avg_spend.values())
truth_path = ROOT / "data" / "true_parameters.csv"
truth = pd.read_csv(truth_path) if truth_path.exists() else None
tracker = pd.read_csv(ROOT / "data" / "brand_tracker_monthly.csv")  # monthly third-party style brand funnel
events = events_frame()  # real dates of the major external events (from the code, so no file is needed)
YEARS = f"{df.week.min().year} to {df.week.max().year}"
N_YEARS = df.week.max().year - df.week.min().year + 1
covid_lost = float(-model.sales.coefs["covid_restrictions"] * df["covid_restrictions"].sum())


# Business lines beyond personal banking (chapter "One brand, many businesses")
LINE_VALUE = {"new_business_accounts": 1000, "new_investing_clients": 600, "new_insurance_policies": 250}  # first-year $
LINE_COLORS = PALETTE[:4]  # personal, business, investing, insurance (fixed order)
FIT_COLORS = {"Strong fit": LONG_C, "Good fit": "#f59a5b", "Partial fit": "#c9b7a8", "Poor fit": BASE_GREY}
# (segment, illustrative share of revenue, how well weekly MMM fits, why)
SEGMENTS = [
    ("Personal Banking", 0.31, "Strong fit", "Millions of customers, frequent decisions, media-sensitive"),
    ("Business Banking (small business)", 0.06, "Good fit", "Many small firms; owners decide like consumers"),
    ("Commercial Banking (mid / large)", 0.08, "Poor fit", "Few large, relationship-led deals; long sales cycles"),
    ("Wealth: direct investing", 0.05, "Good fit", "Online sign-ups that respond to media and markets"),
    ("Wealth: private wealth & advisors", 0.24, "Partial fit", "Referral-led; assets follow markets more than ads"),
    ("Insurance", 0.06, "Good fit", "Many policies, searched and compared online"),
    ("Capital Markets", 0.20, "Poor fit", "Institutional, deal-by-deal; driven by market cycles"),
]


def add_events(fig: go.Figure, numbered: bool = True) -> go.Figure:
    """Mark the major external events on a time chart (dotted line + number; hover for the name)."""
    covid = df.loc[df.covid_restrictions > 0, "week"]
    if len(covid):
        fig.add_vrect(x0=covid.min(), x1=covid.max(), fillcolor=ACCENT_BG, opacity=1, layer="below", line_width=0,
                      annotation_text="COVID-19 restrictions", annotation_position="bottom left",
                      annotation_font=dict(size=11, color=GREY))
    for i, e in enumerate(events.itertuples(), start=1):
        fig.add_vline(x=e.date, line=dict(color=LONG_C, width=1, dash="dot"))
    fig.add_scatter(x=events.date, y=[1.02] * len(events), yaxis="y2", mode="markers+text" if numbered else "markers",
                    text=[str(i) for i in range(1, len(events) + 1)], textposition="top center",
                    marker=dict(color=LONG_C, size=9, symbol="diamond"), showlegend=False,
                    customdata=events[["event", "detail"]], textfont=dict(size=10, color=LONG_C),
                    hovertemplate="%{x|%d %b %Y}<br><b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>")
    fig.update_layout(yaxis2=dict(overlaying="y", range=[0, 1.12], visible=False, fixedrange=True))
    return fig

CHAPTERS = [
    "Executive summary",
    "The business question",
    "Business & brand scorecard",
    "What drives new accounts",
    "Brand: the long game",
    "One brand, many businesses",
    "Creative: the multiplier",
    "Price & competition",
    "Where the next dollar works hardest",
    "Plan & forecast",
    "Budget reallocation forecast",
    "Recommendations & decisions",
    "How confident are we?",
    "Appendix: method",
]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown(f"### 🏦 {BANK}")
st.sidebar.caption(f"Marketing Mix Review, {df.week.min().year} to {df.week.max().year}. Fictional bank, synthetic data.")
# Defaults live in session_state (and app.py keeps them alive across page switches)
for _k, _v in {"chapter": CHAPTERS[0], "level": "Executive", "value_per_account": 450, "tv_score": 3.5}.items():
    st.session_state.setdefault(_k, _v)
chapter = st.sidebar.radio("Chapters", CHAPTERS, key="chapter",
                           format_func=lambda c: f"{CHAPTERS.index(c)}. {c}" if CHAPTERS.index(c) else f"★ {c}")
st.sidebar.divider()
level = st.sidebar.segmented_control("Detail level", ["Executive", "Detailed", "Analyst"], key="level",
                                     help="Executive: headline and proof only. Detailed: tables and extra charts. "
                                          "Analyst: methods and caveats too.") or "Executive"
DETAIL = level in ("Detailed", "Analyst")
ANALYST = level == "Analyst"
value_per_account = st.sidebar.number_input(
    "Value of one new account ($, first-year revenue)", min_value=50, max_value=2000, step=25, key="value_per_account",
    help="Turns 'new accounts' into dollars. Change it to see how ROI moves.")
st.sidebar.caption("New to MMM? Open the **Beginner's guide** page at the top of this sidebar.")

# ---------------------------------------------------------------------------
# Toolbar: jump straight to any chapter from the top of the page
# ---------------------------------------------------------------------------
NAV = ["★ Summary", "1 Question", "2 Scorecard", "3 Drivers", "4 Brand", "5 Businesses", "6 Creative",
       "7 Price", "8 Next dollar", "9 Plan", "10 Reallocate", "11 Decisions", "12 Confidence", "13 Method"]


def _nav() -> None:
    if st.session_state.get("nav_bar"):
        st.session_state.chapter = CHAPTERS[NAV.index(st.session_state.nav_bar)]


st.session_state.nav_bar = NAV[CHAPTERS.index(chapter)]
with st.container(key="toolbar"):
    st.pills("Jump to a chapter", NAV, key="nav_bar", on_change=_nav, label_visibility="collapsed")

# Headline numbers
roi = model.roi_table(value_per_account)
contrib = model.contributions()
media_share = contrib[LABELS].sum().sum() / df["new_accounts"].sum()
total_spend_k = df[CHANNELS].to_numpy().sum()
roi_short_all = roi["short_accounts"].sum() * value_per_account / 1000 / total_spend_k
roi_total_all = roi["accounts"].sum() * value_per_account / 1000 / total_spend_k
long_share = roi["long_accounts"].sum() / roi["accounts"].sum()
annual_budget_m = weekly_budget * 52 / 1000


@st.cache_data
def best_plan(_m, budget):
    return optimise_budget(_m, budget, creative_score=3.5)


# Reallocation scenarios: how far any one channel may move from today's spend
SCENARIOS = {"Cautious": 0.2, "Recommended": 0.5, "Bold": 0.8}


@st.cache_data
def scenario_plan(_m, budget, max_change, hold):
    return optimise_budget(_m, budget, max_change, creative_score=3.5, hold=hold)


@st.cache_data
def scenario_forecast(_m, plan_values):
    return revenue_impact_forecast(_m, dict(zip(CHANNELS, plan_values)), 1.0, creative_score=3.5)


# All plan comparisons assume an average (3.5-star) TV ad, the same as the planner's "today"
opt_plan = best_plan(model, weekly_budget)
today_out = plan_outcome(model, avg_spend, value_per_account, creative_score=3.5)
opt_out = plan_outcome(model, opt_plan, value_per_account, creative_score=3.5)
uplift_accounts_yr = (opt_out.weekly_accounts.sum() - today_out.weekly_accounts.sum()) * 52
uplift_rev_yr = uplift_accounts_yr * value_per_account / 1e6
uplift_pct = opt_out.weekly_accounts.sum() / today_out.weekly_accounts.sum() - 1

# Stability of each channel's estimate = how much its ROI moved across 6 re-runs on
# re-simulated data (see 'How confident are we?'). NOTE: this measures repeatability, not accuracy: a
# stable estimate can still be biased, so big moves are still worth validating.
_stab = R["stability"].groupby("channel")["estimated_ROI"].agg(["min", "max", "median"])
_spread = (_stab["max"] - _stab["min"]) / _stab["median"]
STABILITY = {ch: ("Stable" if s < 0.5 else "Moderate" if s < 1.0 else "Unstable") for ch, s in _spread.items()}
UNCERTAIN = {ch for ch, c in STABILITY.items() if c == "Unstable"}

# Creative: value of moving from an average (3.5-star) ad to the best (4.5-star) ad
_tv = avg_spend["tv"]
creative_gain_yr = float(model.weekly_response("tv", _tv, 4.5) - model.weekly_response("tv", _tv, 3.5)) * 52


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def header(headline: str, key_takeaway: str) -> None:
    n = CHAPTERS.index(chapter)
    st.caption(f"{BANK.upper()} · MARKETING MIX REVIEW · "
               + ("EXECUTIVE SUMMARY" if n == 0 else f"CHAPTER {n} OF {len(CHAPTERS) - 1}: {chapter.upper()}"))
    st.title(headline)
    takeaway(key_takeaway)


def _go(step: int) -> None:
    st.session_state.chapter = CHAPTERS[(CHAPTERS.index(st.session_state.chapter) + step) % len(CHAPTERS)]


def footer() -> None:
    """Previous / next buttons, so the story can be presented like a deck."""
    st.divider()
    n = CHAPTERS.index(chapter)
    c1, _, c3 = st.columns([1, 2, 1])
    if n > 0:
        c1.button(f"← {CHAPTERS[n - 1]}", on_click=_go, args=(-1,), width="stretch")
    if n < len(CHAPTERS) - 1:
        c3.button(f"{CHAPTERS[n + 1]} →", on_click=_go, args=(1,), width="stretch", type="primary")


def shift_chart(title: str) -> go.Figure:
    """The optimiser's budget moves, flagging channels where the model is less certain."""
    shift = pd.DataFrame({"Channel": LABELS, "Change": [opt_plan[c] / avg_spend[c] - 1 for c in CHANNELS]})
    shift = shift.sort_values("Change")
    text = [f"{v:+.0%}" + ("  · test first" if ch in UNCERTAIN else "") for ch, v in zip(shift.Channel, shift.Change)]
    fig = go.Figure(go.Bar(x=shift.Change, y=shift.Channel, orientation="h",
                           marker_color=[LONG_C if v >= 0 else BASE_GREY for v in shift.Change],
                           text=text, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.0%}<extra></extra>"))
    fig.update_layout(title=title, xaxis_tickformat="+.0%", xaxis_range=[-1.3, 1.05], xaxis_tickvals=[-0.5, 0, 0.5])
    return fig


def creative_table() -> pd.DataFrame:
    """Did each TV ad beat or miss expectations?

    We take the model that IGNORES creative quality and average its errors
    (actual minus predicted) over the weeks each ad was on air. If pre-test scores
    mean something, high-scoring ads should beat that model.
    """
    nc = R["no_creative"]
    cons_smooth = df["brand_consideration"].rolling(5, center=True, min_periods=1).mean()
    d = df.assign(acc_gap=df["new_accounts"] - nc.sales.fitted, cons_gap=cons_smooth - nc.brand.fitted)
    g = d.groupby("tv_creative", sort=False).agg(
        style=("tv_creative_style", "first"), score=("tv_creative_score", "first"),
        on_air_from=("week", "min"), tv_spend_k=("tv", "sum"),
        accounts_vs_expected=("acc_gap", "mean"), consideration_vs_expected=("cons_gap", "mean"))
    g["on_air_from"] = g["on_air_from"].dt.strftime("%b %Y")
    return g.reset_index()


# ===========================================================================
# EXECUTIVE SUMMARY
# ===========================================================================
if chapter == "Executive summary":
    header(f"Marketing drives {media_share:.0%} of new accounts, and the same budget can deliver ${uplift_rev_yr:,.1f}M more a year",
           f"Every $1 of marketing returns <b>${roi_total_all:.2f}</b>, but {long_share:.0%} of that value arrives months later "
           f"through the brand. Short-term reporting misses it, and that is why the budget is not yet in the right place.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("New accounts driven by marketing", f"{media_share:.0%}",
              help="The rest would open anyway: brand built over decades, branches, seasonality")
    c2.metric("Return on every $1 of marketing", f"${roi_total_all:.2f}",
              f"${roi_short_all:.2f} counting short-term only", delta_color="off")
    c3.metric("Value that arrives through the brand", f"{long_share:.0%}",
              help="Accounts that come through higher brand consideration, weeks or months after the ad")
    c4.metric("Upside, same total budget", f"+${uplift_rev_yr:,.1f}M / yr",
              f"+{uplift_accounts_yr:,.0f} accounts", delta_color="off")

    left, right = st.columns([5, 4], gap="large")
    with left:
        st.markdown(f"""
#### Four things we learned
1. **Brand building pays, just later.** TV, Out-of-Home and Radio look average on this week's sales but are among our
   best investments once their brand effect is counted.
2. **Creative quality is a multiplier.** Ads that score higher in pre-testing deliver more in market. Moving from an
   average to a top-scoring ad is worth ≈ **{creative_gain_yr:,.0f} accounts a year** on the same TV budget.
3. **Some channels are full, others have room.** Re-mixing the same budget lifts marketing-driven accounts by
   **{uplift_pct:+.0%}**.
4. **Marketing works for the whole bank.** The same brand media also win small-business, investing and insurance
   clients, so judging marketing on personal banking alone undervalues it (see *One brand, many businesses*).

#### The decisions we are asking for
1. **Approve the budget re-mix** shown on the right for next year's plan.
2. **Protect brand media** and judge it on brand consideration as well as short-term sales.
3. **Set a creative bar:** only air TV that scores 3.5+ stars in pre-testing.
4. **Fund geo tests** for the channels marked *test first* before making the full move.
""")
    with right:
        show(shift_chart("Recommended budget shift, same total budget"), 380, "closest")
        st.caption("“Test first” = the model is less certain about this channel (see *How confident are we?*).")
    footer()


# ===========================================================================
# 1. THE BUSINESS QUESTION
# ===========================================================================
elif chapter == "The business question":
    header("We spend about ${:,.0f}M a year on marketing. What is it really buying us?".format(annual_budget_m),
           "The CMO's question has three parts: what is working, what is our marketing doing for the brand, and how "
           f"should we spend next year? We answer it with {N_YEARS} years of weekly data across {len(CHANNELS)} channels, "
           "through COVID-19, the inflation and rate shock, and the 2025 trade and geopolitical shocks.")
    st.markdown(f"""
**{BANK}** is a *fictional* Toronto-headquartered bank, sized like one of the ten largest retail banks in North America,
with customers in Canada and the US. It runs {len(CHANNELS)} channels, the mix a large Canadian bank typically buys (from TV and
sports sponsorships to search, comparison sites and direct mail), and four big campaigns timed to the moments when
people choose a bank: tax season, first homes, back-to-school and holiday spending.
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weeks of data", f"{len(df)}", f"{df.week.min():%b %Y} to {df.week.max():%b %Y}", delta_color="off")
    c2.metric("New accounts per week", f"{df.new_accounts.mean():,.0f}")
    c3.metric("Brand consideration", f"{df.brand_consideration.mean():.0f}%", "weekly survey", delta_color="off")
    c4.metric(f"Marketing spend, {N_YEARS} years", f"${total_spend_k / 1000:,.0f}M")

    st.markdown("#### The questions this review answers")
    st.dataframe(pd.DataFrame([
        ("How much did each channel drive?", "3. What drives new accounts"),
        ("What was the ROI of each channel?", "4. Brand: the long game · 8. Where the next dollar works hardest"),
        ("How should we allocate budget to maximise ROI?", "9. Plan & forecast · 10. Budget reallocation forecast"),
        ("Should we change prices? If so, by how much?", "7. Price & competition (sign-up bonus, savings rate)"),
        ("What is the impact of competitors' advertising?", "7. Price & competition (share of voice)"),
        ("Have we saturated any channels?", "8. Where the next dollar works hardest (response curves)"),
        ("How did COVID-19 affect the business?", "1. The business question (below)"),
        ("What does marketing do for the brand, creative and other businesses?", "4. Brand · 5. Businesses · 6. Creative"),
    ], columns=["Question", "Where to find the answer"]), hide_index=True, width="stretch")

    st.markdown("#### Nine years, and the outside world kept moving")
    yearly = df.set_index("week").new_accounts.rolling(13, center=True, min_periods=4).mean()
    fig = go.Figure()
    fig.add_scatter(x=df.week, y=df.new_accounts, name="New accounts (weekly)", line=dict(color=BASE_GREY, width=1))
    fig.add_scatter(x=yearly.index, y=yearly.values, name="13-week average", line=dict(color=LONG_C, width=2.5))
    add_events(fig)
    fig.update_layout(title="New accounts per week, with the major external events (hover a diamond)",
                      yaxis_title="Accounts per week")
    show(fig, 400, "closest")
    ev = events.assign(**{"#": range(1, len(events) + 1), "Date": events.date.dt.strftime("%d %b %Y")})
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.dataframe(ev[["#", "Date", "event", "type", "detail"]].rename(
            columns={"event": "Event", "type": "Type", "detail": "What happened"}), hide_index=True, width="stretch")
    with c2:
        trough = df.loc[(df.week >= "2020-03-01") & (df.week <= "2020-07-01"), "new_accounts"].min()
        before = df.loc[(df.week >= "2019-03-01") & (df.week <= "2019-07-01"), "new_accounts"].mean()
        st.metric("COVID-19: worst week vs the same months of 2019", f"{trough / before - 1:+.0%}",
                  help="Lowest weekly accounts in spring 2020 vs the spring 2019 average")
        st.metric("Accounts lost to COVID-19 restrictions (model)", f"≈ {covid_lost / 1000:,.0f}K",
                  help="Branches closed or quiet from March 2020 to spring 2022. The model measures this separately, "
                       "so marketing is not blamed for the drop.")
        st.caption("Event dates are real; the size of each effect in this demo is synthetic.")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=df.week, y=df.new_accounts, line=dict(color=INK, width=2), name="Accounts"))
        fig.update_layout(title="Business result: new accounts per week", showlegend=False)
        show(fig, 300)
    with c2:
        fig = go.Figure(go.Scatter(x=df.week, y=df.brand_consideration, line=dict(color=LONG_C, width=2),
                                   name="Consideration"))
        fig.update_layout(title="Brand health: % who would consider us", showlegend=False, yaxis_ticksuffix="%")
        show(fig, 300)

    spend_share = (df[CHANNELS].sum() / total_spend_k).rename(index=CHANNEL_LABELS).sort_values()
    fig = go.Figure(go.Bar(x=spend_share.values, y=spend_share.index, orientation="h",
                           marker_color=[COLORS[c] for c in spend_share.index],
                           text=[f"{v:.0%}" for v in spend_share.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.0%} of spend<extra></extra>"))
    fig.update_layout(title=f"Where the money goes (share of {N_YEARS}-year spend; colour = channel family)",
                      xaxis_tickformat=".0%")
    show(fig, 420, "closest")
    shift = df.assign(year=df.week.dt.year).groupby("year")[CHANNELS].sum()
    shift = shift.T.groupby(lambda c: CHANNEL_FAMILY[c]).sum().T
    shift = shift.div(shift.sum(axis=1), axis=0)
    fig = go.Figure([go.Bar(x=shift.index, y=shift[f], name=f, marker_color=FAMILY_COLORS[f],
                            hovertemplate=f + " %{x}: %{y:.0%}<extra></extra>") for f in FAMILY_COLORS])
    fig.update_layout(barmode="stack", title="The media mix moved from traditional to digital", yaxis_tickformat=".0%",
                      bargap=0.25)
    show(fig, 320, "closest")

    if DETAIL:
        st.subheader("Campaigns overlap, so we need a model to separate their effects")
        campaigns = {
            "campaign_tax_season": ("Tax Season: savings & investments", "Search, Email, Branch, Affiliates"),
            "campaign_spring_mortgage": ("Spring Mortgage: first homes", "TV, Search, Radio, Direct Mail"),
            "campaign_back_to_school": ("Back-to-School: student banking", "Social, Display, Out-of-Home, Online Video"),
            "campaign_holiday_cashback": ("Holiday Cashback Card", "TV, Social, Email, Out-of-Home, Affiliates, Direct Mail"),
        }
        rows = []
        for col, (name, chans) in campaigns.items():
            live = df[df[col] == 1].copy()
            live["block"] = (live.week.diff() != pd.Timedelta(weeks=1)).cumsum()
            for _, g in live.groupby("block"):
                rows.append({"Campaign": name, "Start": g.week.min(), "End": g.week.max() + pd.Timedelta(days=6),
                             "Channels": chans})
        fig = px.timeline(pd.DataFrame(rows), x_start="Start", x_end="End", y="Campaign",
                          hover_data=["Channels"], color_discrete_sequence=[GREY])
        fig.update_yaxes(autorange="reversed", title="")
        show(fig, 260, "closest")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=df.week, y=df.interest_rate, line=dict(color=INK, width=2, shape="hv")))
            fig.update_layout(title="Outside factor: Bank of Canada policy rate, % (public data)", showlegend=False)
            show(fig, 260)
        with c2:
            fig = go.Figure(go.Scatter(x=df.week, y=df.competitor_promo_index, line=dict(color=INK, width=2)))
            fig.update_layout(title="Outside factor: competitor sign-up bonus activity (0 to 1)", showlegend=False)
            show(fig, 260)
    if ANALYST:
        with st.expander("Raw data (what the analyst receives)"):
            st.dataframe(df, width="stretch", hide_index=True)
    footer()


# ===========================================================================
# 2. BUSINESS & BRAND SCORECARD
# ===========================================================================
elif chapter == "Business & brand scorecard":
    yr = df.assign(year=df.week.dt.year).groupby("year").agg(
        accounts=("new_accounts", "sum"), deposits=("new_deposits_m", "sum"),
        storm_days=("severe_weather_days", "sum"), consideration=("brand_consideration", "mean"))
    yr["spend"] = df.assign(year=df.week.dt.year).groupby("year")[CHANNELS].sum().sum(axis=1) / 1000   # $M
    yr["mkt_accounts"] = contrib[LABELS].sum(axis=1).groupby(df.week.dt.year).sum()
    yr["revenue"] = yr.accounts * value_per_account / 1e6
    yr["cac_blended"] = yr.spend * 1e6 / yr.accounts
    yr["cac_marketing"] = yr.spend * 1e6 / yr.mkt_accounts
    tr = tracker.assign(year=tracker.month.str[:4].astype(int)).groupby("year")[["awareness", "consideration", "preference"]].mean()
    last, prev = yr.index.max(), yr.index.max() - 1
    L, P = yr.loc[last], yr.loc[prev]

    header(f"{last}: {L.accounts / 1e6:,.2f}M new accounts and ${L.deposits / 1000:,.1f}B in new deposits, "
           f"for ${L.spend:,.0f}M of media",
           f"The business numbers and the brand funnel side by side. Media cost <b>${L.cac_blended:,.0f} per new account</b> "
           f"overall, or ${L.cac_marketing:,.0f} per account that marketing actually drove. Awareness, consideration and "
           f"preference come from a monthly third-party style survey of {int(tracker.sample_size.iloc[0]):,} adults.")

    k = st.columns(6)
    k[0].metric(f"New accounts, {last}", f"{L.accounts / 1e6:,.2f}M", f"{L.accounts / P.accounts - 1:+.1%} vs {prev}")
    k[1].metric("New deposits", f"${L.deposits / 1000:,.1f}B", f"{L.deposits / P.deposits - 1:+.1%}",
                help="Opening balances brought in by the new accounts")
    k[2].metric("1st-year revenue", f"${L.revenue:,.0f}M", f"{L.revenue / P.revenue - 1:+.1%}",
                help=f"New accounts × ${value_per_account:,} (sidebar)")
    k[3].metric("Media spend", f"${L.spend:,.1f}M", f"{L.spend / P.spend - 1:+.1%}", delta_color="inverse")
    k[4].metric("Cost / account", f"${L.cac_blended:,.0f}", f"{L.cac_blended / P.cac_blended - 1:+.1%}",
                delta_color="inverse", help="Media spend ÷ all new accounts (blended acquisition cost)")
    k[5].metric("Consideration", f"{tr.loc[last, 'consideration']:.1f}%",
                f"{tr.loc[last, 'consideration'] - tr.loc[prev, 'consideration']:+.1f} pts", help="Monthly tracker, yearly average")

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = go.Figure()
        for col, color in [("awareness", PALETTE[0]), ("consideration", LONG_C), ("preference", PALETTE[2])]:
            fig.add_scatter(x=pd.to_datetime(tracker.month), y=tracker[col], name=col.capitalize(),
                            line=dict(color=color, width=2), mode="lines")
        fig.update_layout(title="Brand funnel, monthly tracker (% of adults)", yaxis_ticksuffix="%", yaxis_range=[0, 85])
        show(fig, 360)
    with c2:
        last_q = tracker.tail(3)[["awareness", "consideration", "preference"]].mean()
        fig = go.Figure(go.Funnel(y=["Aware of us", "Would consider us", "Prefer us"], x=last_q.values,
                                  texttemplate="%{x:.0f}%", textfont=dict(color="white"),
                                  marker=dict(color=[PALETTE[0], LONG_C, PALETTE[2]]),
                                  connector=dict(fillcolor="#e6edf6", line=dict(color="#e6edf6", width=1)),
                                  hovertemplate="%{y}: %{x:.1f}% of adults<extra></extra>"))
        fig.update_layout(title=f"Funnel today (last 3 months of {last})")
        show(fig, 360, "closest")
    st.caption(f"Of those aware of us, {last_q.consideration / last_q.awareness:.0%} would consider us and "
               f"{last_q.preference / last_q.consideration:.0%} of those prefer us. The model uses consideration, the middle "
               "of the funnel, because it is the stage that moves new accounts.")

    st.markdown("#### Scorecard by year")
    sc = pd.DataFrame({
        "New accounts": yr.accounts, "New deposits ($B)": yr.deposits / 1000, "First-year revenue ($M)": yr.revenue,
        "Media spend ($M)": yr.spend, "Cost per new account ($)": yr.cac_blended,
        "Cost per marketing-driven account ($)": yr.cac_marketing,
        "Awareness (%)": tr.awareness, "Consideration (%)": tr.consideration, "Preference (%)": tr.preference,
        "Severe-weather days": yr.storm_days}).T
    sc.columns = [str(c) for c in sc.columns]
    fmt = {"New accounts": "{:,.0f}", "New deposits ($B)": "{:,.2f}", "First-year revenue ($M)": "{:,.0f}",
           "Media spend ($M)": "{:,.1f}", "Cost per new account ($)": "{:,.0f}", "Cost per marketing-driven account ($)": "{:,.0f}",
           "Awareness (%)": "{:.1f}", "Consideration (%)": "{:.1f}", "Preference (%)": "{:.1f}", "Severe-weather days": "{:,.0f}"}
    st.dataframe(pd.DataFrame({c: [fmt[i].format(v) for i, v in sc[c].items()] for c in sc.columns}, index=sc.index),
                 width="stretch")

    st.markdown("#### Data sources behind the model")
    st.dataframe(pd.DataFrame([
        (f"Media spend, {len(CHANNELS)} channels", "Media agency / finance", "Weekly", "Model input", "Synthetic"),
        ("TV creative pre-test scores", "Creative testing vendor", "Per ad", "Creative quality", "Synthetic"),
        ("New accounts and deposits", "Bank core systems", "Weekly", "Business KPI", "Synthetic"),
        ("Brand consideration (weekly)", "Always-on brand tracker", "Weekly", "Brand KPI (model stage A)", "Synthetic"),
        ("Brand funnel: awareness, consideration, preference",
         f"Third-party research firm, n={int(tracker.sample_size.iloc[0]):,} / month", "Monthly", "Brand health scorecard", "Synthetic"),
        ("Bank of Canada policy rate", "Bank of Canada", "Monthly", "Outside factor", "Real, public"),
        ("Holidays (Canada and US)", "Public calendar", "Weekly", "Outside factor", "Real calendar"),
        ("Competitor sign-up bonus activity", "Competitive intelligence", "Weekly", "Outside factor", "Synthetic"),
        ("Competitor advertising spend ($M)", "Ad-spend monitoring service", "Weekly", "Outside factor, share of voice", "Synthetic"),
        ("Our sign-up bonus and savings rate", "Product and pricing team", "Weekly", "Pricing levers", "Synthetic"),
        ("Stock market index", "Market data feed", "Weekly", "Outside factor (direct investing)", "Synthetic"),
        ("Business banking, investing and insurance sales", "Line-of-business systems", "Weekly", "Business-line KPIs", "Synthetic"),
        ("Severe-weather days", "Weather service", "Weekly", "Outside factor", "Synthetic"),
        ("COVID-19 restrictions (0 to 1)", "Government response tracker", "Weekly", "Outside factor",
         "Synthetic, shaped like Canada's timeline"),
        ("Consumer confidence index", "Conference Board / survey firm", "Weekly", "Outside factor", "Synthetic"),
        ("Major external events", "News, central bank, statistics agency", "Dated", "Timeline markers", "Real dates"),
    ], columns=["Data", "Typical source", "Frequency", "Used for", "In this demo"]), hide_index=True, width="stretch")

    if DETAIL:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig = go.Figure(go.Bar(x=df.week, y=df.severe_weather_days, marker_color=PALETTE[6],
                                   hovertemplate="%{x|%d %b %Y}: %{y} severe-weather days<extra></extra>"))
            fig.update_layout(title="Outside factor: severe-weather days per week", yaxis_title="Days", showlegend=False)
            show(fig, 280, "closest")
        with c2:
            storm = -model.sales.coefs["severe_weather_days"]
            st.markdown(f"""
##### What weather does
Each severe-weather day (snowstorm, extreme cold, heavy rain) keeps about **{storm:,.0f} account openings** away, mostly
people who would have walked into a branch. A bad winter week with 4 storm days costs ≈ {4 * storm:,.0f} accounts.

Leaving weather out would make January campaigns look weaker than they are. With weather in the model, marketing
is not blamed for the snow.
""")
    footer()


# ===========================================================================
# 3. WHAT DRIVES NEW ACCOUNTS
# ===========================================================================
elif chapter == "What drives new accounts":
    top = roi.sort_values("accounts", ascending=False).iloc[0]
    header(f"{1 - media_share:.0%} of accounts come from our base. Marketing adds the other {media_share:.0%}.",
           f"Our brand, branches and the seasons bring in most accounts every week. Marketing adds {media_share:.0%} on top, and "
           f"<b>{top.channel}</b> is the biggest single driver. Our bonus offers, interest rates, rivals' bonuses and advertising, and the weather also "
           "move the numbers, "
           "so the model separates them out before giving marketing any credit.")
    stack = contrib[LABELS].T.groupby(FAMILY_OF).sum().T
    stack.insert(0, "Bonus & rate offers", contrib[list(PRICE_LEVERS.values())].sum(axis=1))
    stack.insert(0, "Base (no marketing)", contrib["Baseline"] + contrib[list(OUTSIDE_FACTORS.values())].sum(axis=1))
    stack.insert(0, "week", contrib["week"])
    order = ["Base (no marketing)", "Bonus & rate offers"] + list(FAMILY_COLORS)
    long_c = stack.melt(id_vars="week", value_vars=order, var_name="Driver", value_name="accounts")
    fig = px.area(long_c, x="week", y="accounts", color="Driver",
                  color_discrete_map={**FAMILY_COLORS, "Base (no marketing)": BASE_GREY, "Bonus & rate offers": PALETTE[3]},
                  category_orders={"Driver": order}, labels={"accounts": "Accounts per week", "week": ""})
    fig.update_traces(line=dict(width=0.5))
    add_events(fig)
    fig.update_layout(title="New accounts each week, split into what drove them (marketing grouped by channel family)")
    show(fig, 430)

    c1, c2 = st.columns([3, 2])
    with c1:
        totals = roi.sort_values("accounts")
        fig = go.Figure(go.Bar(x=totals.accounts, y=totals.channel, orientation="h",
                               marker_color=[COLORS[c] for c in totals.channel],
                               text=[f"{v / 1000:,.0f}K" for v in totals.accounts], textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}: %{x:,.0f} accounts<extra></extra>"))
        fig.update_layout(title=f"Accounts brought by each channel, {N_YEARS} years (short + long-term)")
        show(fig, 460, "closest")
    with c2:
        eff = contrib[list(OUTSIDE_FACTORS.values())]
        fig = go.Figure(go.Bar(x=eff.max() - eff.min(), y=eff.columns, orientation="h", marker_color=GREY,
                               hovertemplate="%{y}: swing of %{x:,.0f} accounts/week<extra></extra>"))
        fig.update_layout(title="Outside factors: best vs worst week swing", xaxis_title="Accounts per week")
        show(fig, 340, "closest")
    if DETAIL:
        m = model.metrics["sales_fit"]
        st.markdown(f"**Model fit:** explains {m['r2']:.0%} of the week-to-week movement, average error {m['mape']:.1f}%. "
                    f"Each +1 point on the policy rate costs about {-model.sales.coefs['interest_rate']:,.0f} accounts a week.")
        fig = go.Figure()
        fig.add_scatter(x=df.week, y=df.new_accounts, name="Actual", line=dict(color=INK, width=2))
        fig.add_scatter(x=df.week, y=model.sales.fitted, name="Model", line=dict(color=PALETTE[1], width=2, dash="dot"))
        fig.update_layout(title="Actual vs model", yaxis_title="Accounts per week")
        show(fig, 300)
    footer()


# ===========================================================================
# 4. BRAND: THE LONG GAME
# ===========================================================================
elif chapter == "Brand: the long game":
    k = model.k_brand
    r_by = roi.set_index("key")
    tv_long_share = r_by.loc["tv", "long_accounts"] / r_by.loc["tv", "accounts"]
    header(f"{long_share:.0%} of marketing's value arrives through the brand, and short-term reports miss it",
           f"Brand media raise consideration, and each extra point of consideration is worth about <b>{k:,.0f} accounts a "
           f"week</b> (≈ ${k * 52 * value_per_account / 1e6:,.1f}M a year). Counting it lifts marketing ROI from "
           f"${roi_short_all:.2f} to ${roi_total_all:.2f}. Judge brand media on short-term sales alone and we would cut the wrong things.")
    c1, c2 = st.columns(2)
    with c1:
        br = roi[roi.key.isin(BRAND_CHANNELS)].sort_values("ROI", ascending=False)
        fig = go.Figure()
        fig.add_bar(x=br.channel, y=br.ROI_short, name="Short-term only", marker_color=SHORT_C,
                    text=[f"${v:.2f}" for v in br.ROI_short], textposition="outside")
        fig.add_bar(x=br.channel, y=br.ROI, name="Including brand effect", marker_color=LONG_C,
                    text=[f"${v:.2f}" for v in br.ROI], textposition="outside")
        fig.update_layout(barmode="group", title="ROI of brand channels: two ways of counting",
                          yaxis_title="$ returned per $1")
        show(fig, 380, "closest")
    with c2:
        r = roi.sort_values("accounts")
        fig = go.Figure()
        fig.add_bar(x=r.short_accounts, y=r.channel, orientation="h", name="Short-term (within weeks)",
                    marker_color=SHORT_C, hovertemplate="%{y}: %{x:,.0f}<extra>short-term</extra>")
        fig.add_bar(x=r.long_accounts, y=r.channel, orientation="h", name="Long-term (via brand)",
                    marker_color=LONG_C, hovertemplate="%{y}: %{x:,.0f}<extra>long-term</extra>")
        fig.update_layout(barmode="stack", title="Accounts by channel, short vs long-term", bargap=0.35)
        show(fig, 380, "closest")
    st.markdown(f"**{tv_long_share:.0%} of TV's value arrives after the week it airs.** Its brand effect has a half-life "
                f"of about {half_life(model.brand.media_params['tv']['decay']):.0f} weeks, against about "
                f"{half_life(model.sales.media_params['tv']['decay']):.0f} for its short-term effect.")
    if DETAIL:
        cons_smooth = df["brand_consideration"].rolling(5, center=True, min_periods=1).mean()
        fig = go.Figure()
        fig.add_scatter(x=df.week, y=df.brand_consideration, name="Weekly survey (noisy)", mode="markers",
                        marker=dict(color=BASE_GREY, size=5))
        fig.add_scatter(x=df.week, y=cons_smooth, name="5-week average", line=dict(color=INK, width=2))
        fig.add_scatter(x=df.week, y=model.brand.fitted, name="Explained by brand media + competitors",
                        line=dict(color=LONG_C, width=2, dash="dot"))
        fig.update_layout(title="Brand media move the brand tracker", yaxis_ticksuffix="%")
        show(fig, 340)
    if ANALYST:
        with st.expander("For analysts: how the brand link is estimated", expanded=True):
            st.markdown(f"""
* **Stage A** regresses the 5-week-smoothed tracker on long-adstock brand media (decay grid 0.6 to 0.95) plus competitor activity.
  Fit: R² = {model.metrics['brand_fit']['r2']:.2f}.
* **Stage B** uses the *fitted* consideration from stage A as a regressor in the accounts model. Using the raw survey would
  bias the brand coefficient toward zero (**attenuation bias** from measurement error), a classic trap with tracking data.
* Long-term value of a channel = stage-A contribution (points) × {k:,.0f} accounts per point.
""")
    footer()


# ===========================================================================
# 5. ONE BRAND, MANY BUSINESSES
# ===========================================================================
elif chapter == "One brand, many businesses":
    lines = R["lines"]
    lt_path = ROOT / "data" / "true_parameters_by_line.csv"
    line_truth = pd.read_csv(lt_path) if lt_path.exists() else None
    values = {**LINE_VALUE, "new_accounts": value_per_account}
    rows, by_channel = [], []
    for kpi, m in lines.items():
        name, unit, sub_brand = BUSINESS_LINES[kpi]
        r = m.roi_table(values[kpi])
        c = m.contributions()
        units = m.data[kpi]
        rows.append({"Business line": name, "Sub-brand": sub_brand, "Weekly KPI": unit,
                     "Per week (last year)": units.iloc[-52:].mean(), "Value per unit ($)": values[kpi],
                     "Driven by marketing": c[LABELS].sum().sum() / units.sum(),
                     "Marketing value ($M / yr)": r["revenue_$M"].sum() / N_YEARS,
                     "Via brand": r["long_accounts"].sum() / r["accounts"].sum(),
                     "Per consideration point ($M / yr)": m.k_brand * 52 * values[kpi] / 1e6,
                     "Best next dollar": r.sort_values("mROI").channel.iloc[-1],
                     "Model fit (R²)": m.metrics["sales_fit"]["r2"]})
        by_channel.append(r.assign(line=name)[["line", "key", "channel", "ROI", "mROI", "revenue_$M"]])
    lines_tbl = pd.DataFrame(rows)
    bc = pd.concat(by_channel)
    roi_all = bc.groupby("line", sort=False)["revenue_$M"].sum().sum() * 1000 / total_spend_k
    other_m = lines_tbl["Marketing value ($M / yr)"].iloc[1:].sum()
    tv = bc[bc.key == "tv"]
    tv_other = 1 - tv.iloc[0]["revenue_$M"] / tv["revenue_$M"].sum()

    header(f"Counted across every business it serves, marketing returns ${roi_all:.2f} per $1, not ${roi_total_all:.2f}",
           f"Until now we measured personal banking only. The same ads and the same brand also win small-business clients, "
           f"investors and insurance customers, worth another <b>${other_m:,.0f}M a year</b>. Brand media gain the most: "
           f"{tv_other:.0%} of TV's value lands outside personal banking. For Commercial Banking and Capital Markets we "
           f"use other measures, because weekly MMM does not fit how those clients buy.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Return per $1, all business lines", f"${roi_all:.2f}", f"${roi_total_all:.2f} personal banking only",
              delta_color="off")
    c2.metric("Extra value, other lines", f"${other_m:,.0f}M / yr", delta_color="off",
              help="Business banking, direct investing and insurance, at the first-year values in the table below")
    c3.metric("TV value landing outside personal", f"{tv_other:.0%}")
    c4.metric("1 brand point, whole bank", f"${lines_tbl['Per consideration point ($M / yr)'].sum():,.1f}M / yr",
              f"${lines_tbl['Per consideration point ($M / yr)'].iloc[0]:,.1f}M personal only", delta_color="off")

    left, right = st.columns([1, 1], gap="large")
    with left:
        order = bc.groupby("channel")["ROI"].sum().sort_values().index
        fig = go.Figure()
        for i, (name, g) in enumerate(bc.groupby("line", sort=False)):
            g = g.set_index("channel").loc[order]
            fig.add_bar(x=g.ROI, y=g.index, orientation="h", name=name, marker_color=LINE_COLORS[i],
                        hovertemplate="%{y}: $%{x:.2f} per $1<extra>" + name + "</extra>")
        fig.update_layout(barmode="stack", title="ROI by channel, split by the business line it helps",
                          xaxis_title="$ returned per $1", xaxis_tickprefix="$", bargap=0.3,
                          legend=dict(orientation="h", y=-0.18, traceorder="normal"))
        show(fig, 470, "closest")
    with right:
        seg = pd.DataFrame(SEGMENTS, columns=["Segment", "Share", "Fit", "Why"])
        seg = seg.iloc[::-1]
        fig = go.Figure(go.Bar(x=seg.Share, y=seg.Segment, orientation="h",
                               marker_color=[FIT_COLORS[f] for f in seg.Fit],
                               text=[f"{s:.0%} · {f}" for s, f in zip(seg.Share, seg.Fit)],
                               textposition="outside", cliponaxis=False, customdata=seg.Why,
                               hovertemplate="%{y}<br>%{customdata}<extra></extra>"))
        fig.update_layout(title="Where revenue comes from, and how well weekly MMM fits it",
                          xaxis_tickformat=".0%", xaxis_range=[0, 0.52], xaxis_title="Share of bank revenue (illustrative)")
        show(fig, 470, "closest")
        st.caption("Revenue mix is illustrative, shaped like a large Canadian universal bank. Hover a bar for the reason.")

    st.markdown("#### Where we don't force MMM")
    st.markdown("""
MMM needs many customers making frequent, media-sensitive decisions. **Commercial Banking** (mid-size and large companies),
**private wealth** and **Capital Markets** are the opposite: a few large, relationship-led deals a year, long sales cycles,
and results that follow interest rates and markets far more than advertising. A weekly regression would find noise, or
worse, a confident-looking wrong answer. For these businesses brand still matters, so we measure it differently:

| Business | What we measure instead |
|---|---|
| Commercial Banking | Brand tracker among business decision-makers; account-based marketing reach in target firms; pipeline and win rates for touched vs untouched accounts |
| Private wealth & advisors | Referral sources of new households; net new assets with market moves stripped out; awareness among affluent households |
| Capital Markets | Reputation in institutional client surveys; league-table and share-of-wallet trends; sponsorship and thought-leadership reach |
""")

    if DETAIL:
        st.markdown("#### The business lines we model")
        st.dataframe(lines_tbl.drop(columns=["Model fit (R²)"] if not ANALYST else []).style.format({
            "Per week (last year)": "{:,.0f}", "Value per unit ($)": "${:,.0f}", "Driven by marketing": "{:.0%}",
            "Marketing value ($M / yr)": "${:,.1f}M", "Via brand": "{:.0%}", "Per consideration point ($M / yr)": "${:,.2f}M",
            "Model fit (R²)": "{:.2f}"}), hide_index=True, width="stretch")
        st.caption(f"Value per unit = first-year revenue: personal account ${value_per_account:,} (sidebar), "
                   f"small-business account ${LINE_VALUE['new_business_accounts']:,}, investing client "
                   f"${LINE_VALUE['new_investing_clients']:,}, insurance policy ${LINE_VALUE['new_insurance_policies']:,}. "
                   "All are assumptions to agree with Finance.")
        nd = bc.assign(value=bc.mROI).groupby("channel")["value"].sum().sort_values(ascending=False)
        personal = bc[bc.line == lines_tbl["Business line"].iloc[0]].set_index("channel")["mROI"]
        nd = pd.DataFrame({"Next $1, personal only": personal.reindex(nd.index), "Next $1, all lines": nd})
        st.markdown("#### The next dollar looks different when every line counts")
        nd.index.name = "Channel"
        st.dataframe(nd.style.format("${:.2f}"), width="stretch", height=35 * (len(nd) + 1) + 3)
    if ANALYST:
        with st.expander("For analysts: how the business lines are modelled", expanded=True):
            st.markdown("""
* Each line gets the **same two-stage model**: the brand equation is shared (one brand, one tracker), and each line has its
  own sales equation with its own trend, seasonality, outside factors, media curves and brand coefficient k.
* **Direct investing** adds a stock-market index as an outside factor: sign-ups rise with markets (and jumped in 2020).
* Smaller lines have less signal, so their channel-level estimates are noisier. Use them to see the **total halo**,
  and lean on tests before moving budget for a single small line.
* Next step: optimise the budget on the **sum of value across lines**, not personal accounts alone.
""")
            if line_truth is not None:
                rec = []
                for kpi, m in lines.items():
                    if kpi == "new_accounts" or kpi not in set(line_truth.kpi):
                        continue
                    est = m.roi_table(1.0)["accounts"].sum() / len(m.data)
                    rec.append({"Business line": BUSINESS_LINES[kpi][0], "Estimated units / week from marketing": est,
                                "True units / week": line_truth.loc[line_truth.kpi == kpi, "true_total_per_week"].sum()})
                rec = pd.DataFrame(rec).assign(Gap=lambda d: d.iloc[:, 1] / d.iloc[:, 2] - 1)
                st.dataframe(rec.style.format({rec.columns[1]: "{:,.0f}", rec.columns[2]: "{:,.0f}", "Gap": "{:+.0%}"}),
                             hide_index=True, width="stretch")
                st.caption("Recovery check against the hidden answer key: the model credits marketing with somewhat less "
                           "than the truth for the smaller lines, so these totals are conservative.")
    footer()


# ===========================================================================
# 6. CREATIVE: THE MULTIPLIER
# ===========================================================================
elif chapter == "Creative: the multiplier":
    ct = creative_table()
    corr = np.corrcoef(ct.score, ct.accounts_vs_expected)[0, 1]
    by_style = ct.groupby("style")["accounts_vs_expected"].mean()
    header(f"Better creative is the cheapest budget increase we have: ≈ {creative_gain_yr:,.0f} accounts a year",
           f"Our pre-test scores predict how ads perform in market. High-scoring, story-led ads beat expectations and "
           f"low-scoring, rate-and-feature ads fall short. Moving from an average to a top-scoring ad is worth ≈ "
           f"${creative_gain_yr * value_per_account / 1e6:,.1f}M a year on the same TV budget.")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure(go.Scatter(
            x=ct.score, y=ct.accounts_vs_expected, mode="markers+text", text=ct.tv_creative,
            # ads with the same score get their labels on opposite sides so they don't overlap
            textposition=[("middle left", "middle right")[k % 2] if n > 1 else "top center"
                          for k, n in zip(ct.groupby("score").cumcount(), ct.groupby("score")["score"].transform("size"))],
            marker=dict(size=14, color=LONG_C, line=dict(color="white", width=2)),
            customdata=ct["style"], hovertemplate="%{text}<br>%{customdata}<br>Score %{x}<br>"
                                                  "%{y:+,.0f} accounts/week vs expected<extra></extra>"))
        fig.add_hline(y=0, line_color=GREY, line_dash="dash")
        fig.update_layout(title=f"Each TV ad: pre-test score vs in-market result (correlation {corr:.2f})",
                          xaxis_title="Pre-test score (stars)", yaxis_title="Accounts per week vs expected",
                          xaxis_range=[1.5, 5], showlegend=False)
        show(fig, 420, "closest")
    with c2:
        fig = go.Figure(go.Bar(x=by_style.index, y=by_style.values,
                               marker_color=[LONG_C if v >= 0 else BASE_GREY for v in by_style.values],
                               text=[f"{v:+,.0f}" for v in by_style.values], textposition="outside"))
        fig.add_hline(y=0, line_color=GREY)
        fig.update_layout(title="Emotional vs rational ads", yaxis_title="Accounts per week vs expected",
                          showlegend=False)
        show(fig, 420, "closest")
    st.markdown("**Why it works:** people remember stories and feelings far better than facts. A warm memory linked to "
                "our brand is what comes back at the decision moment (a first home, a first paycheque).")
    if DETAIL:
        with_c, without_c = model.metrics["sales_fit"], R["no_creative"].metrics["sales_fit"]
        st.markdown(f"**Evidence:** adding the pre-test score to the model cuts its error from {without_c['mape']:.2f}% to "
                    f"{with_c['mape']:.2f}%. The chart shows, for the weeks each ad was on air, how many more (or fewer) "
                    "accounts we opened than a model *ignoring* creative expected.")
    if ANALYST:
        with st.expander("For analysts: method and caveats", expanded=True):
            st.markdown(f"""
* TV enters both equations as *quality-weighted* spend: spend × (score ÷ average score).
* The chart is a **residual check** on the plain-spend model: if creative did not matter, its errors would not line up
  with the pre-test score. The same pattern shows in the brand tracker.
* With {len(ct)} ads this is strong direction, not proof: each ad ran in a different season and at a different weight.
""")
            st.dataframe(ct.rename(columns={"tv_creative": "Creative", "tv_spend_k": "TV spend ($K)"}).round(2),
                         hide_index=True, width="stretch")
    footer()


# ===========================================================================
# 7. PRICE & COMPETITION
# ===========================================================================
elif chapter == "Price & competition":
    base_week = float(df["new_accounts"].iloc[-52:].mean())
    offers = df.loc[df.signup_bonus > 0, "signup_bonus"]
    current_bonus = float(offers.iloc[-20:].mean()) if len(offers) else 0.0
    bonus_value = st.session_state.setdefault("price_value", 1200)
    claim = st.session_state.setdefault("price_claim", 4) / 100
    grid = np.arange(0, 825, 25, dtype=float)
    extra = model.bonus_response(grid)
    payout = grid * (claim * base_week + extra)        # everyone the bonus won claims it, plus some who'd have come anyway
    net = extra * bonus_value - payout                 # $ per offer week
    best = float(grid[int(np.argmax(net))])
    net_at = lambda b: float(np.interp(b, grid, net))  # noqa: E731
    rate_k = float(model.sales.coefs["savings_rate_premium"])
    rate_cost = 0.0025 * AVG_DEPOSIT * base_week / (0.25 * rate_k) if rate_k > 0 else np.nan
    comp_direct = float(model.sales.coefs["competitor_media_m"])
    comp_brand = float(model.brand.coefs["competitor_media_m"]) * model.k_brand
    comp_total = comp_direct + comp_brand
    # share of voice compares like with like: our paid advertising (not email, mail or branch) vs rivals' advertising
    paid = [c for c in CHANNELS if CHANNEL_FAMILY[c] in ("Brand & reach", "Digital performance")]
    ours_m = df[paid].sum(axis=1) / 1000
    sov = ours_m / (ours_m + df["competitor_media_m"])

    header(f"Our best sign-up bonus is about ${best:,.0f}, and every extra $1M of rival advertising costs us "
           f"{-comp_total:,.0f} accounts a week",
           f"Price, for a bank, is the sign-up bonus and the savings rate. The bonus works, but with diminishing returns, "
           f"and we pay it to people who would have joined anyway: beyond about <b>${best:,.0f}</b> each extra dollar loses money. "
           f"A higher savings rate buys accounts at ≈ ${rate_cost:,.0f} each, far more than they are worth in year one. "
           f"Rivals' advertising pulls accounts and consideration away from us, so share of voice matters.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best sign-up bonus", f"${best:,.0f}", f"recent offers ≈ ${current_bonus:,.0f}", delta_color="off")
    c2.metric("Gain from moving to it", f"${(net_at(best) - net_at(current_bonus)) / 1000:,.0f}K / wk",
              help="Per offer week. Net value (customers won × value − bonus paid) at the best bonus vs the recent average")
    c3.metric("Cost per account, +0.25 pt rate", f"${rate_cost:,.0f}",
              help=f"Extra interest on the opening deposits of all new accounts (≈ ${AVG_DEPOSIT:,} each) for a year, "
                   "divided by the extra accounts the higher rate brings")
    c4.metric("Rivals +$1M / week of ads", f"{comp_total:,.0f} / wk",
              f"{comp_brand:,.0f} via brand", delta_color="off",
              help="Accounts lost per week; part of the loss comes through lower brand consideration")

    left, right = st.columns([3, 2], gap="large")
    with left:
        fig = go.Figure()
        fig.add_scatter(x=grid, y=net / 1000, name="Net value per offer week", line=dict(color=LONG_C, width=2.5),
                        hovertemplate="$%{x:,.0f} bonus: net $%{y:,.0f}K per offer week<extra></extra>")
        fig.add_scatter(x=grid, y=extra * bonus_value / 1000, name="Value of customers won",
                        line=dict(color=PALETTE[0], width=2, dash="dot"),
                        hovertemplate="$%{x:,.0f} bonus: $%{y:,.0f}K of customers won<extra></extra>")
        fig.add_scatter(x=grid, y=payout / 1000, name="Bonus paid out", line=dict(color=GREY, width=2, dash="dash"),
                        hovertemplate="$%{x:,.0f} bonus: $%{y:,.0f}K paid out<extra></extra>")
        fig.add_vline(x=best, line=dict(color=LONG_C, width=1, dash="dot"),
                      annotation_text=f"best ≈ ${best:,.0f}", annotation_position="top")
        fig.add_vline(x=current_bonus, line=dict(color=GREY, width=1, dash="dot"),
                      annotation_text="recent", annotation_position="bottom right")
        fig.update_layout(title="Should we change the bonus? Value won vs bonus paid, per offer week",
                          xaxis_title="Sign-up bonus ($)", xaxis_tickprefix="$", yaxis_title="$K per offer week",
                          legend=dict(orientation="h", y=-0.22))
        show(fig, 430)
        p1, p2 = st.columns(2)
        p1.number_input("Value of a customer won by the bonus ($, 3 years)", 200, 5000, step=100, key="price_value",
                        help="Bonus customers open a main chequing account, so we value them over three years")
        st.caption(f"Unlike the rest of the review (first-year value, ${value_per_account:,} per account), the bonus is judged "
                   "on three-year value: a bonus buys a main chequing relationship, and judging it on year one alone "
                   "would say never to offer one. Set the value to the sidebar figure to see the first-year view. "
                   "The curve is per week while an offer runs: the model finds no carry-over after an offer ends.")
        p2.number_input("New customers who claim the bonus anyway (%)", 0, 30, step=1, key="price_claim",
                        help="People who would have joined without the bonus but still qualify for it")
    with right:
        yearly_sov = sov.groupby(df.week.dt.year).mean()
        fig = go.Figure(go.Bar(x=yearly_sov.index.astype(str), y=yearly_sov.values, marker_color=LONG_C,
                               text=[f"{v:.0%}" for v in yearly_sov.values], textposition="outside", cliponaxis=False,
                               hovertemplate="%{x}: %{y:.0%} share of voice<extra></extra>"))
        fig.update_layout(title="Share of voice: our paid ads ÷ all banks' ads", yaxis_tickformat=".0%",
                          yaxis_range=[0, max(0.4, float(yearly_sov.max()) * 1.25)])
        show(fig, 300, "closest")
        st.markdown(f"""
**What moves accounts, per week**
* Each **$100 of sign-up bonus** at today's level: about {float(model.bonus_response(current_bonus + 50) - model.bonus_response(current_bonus - 50)):,.0f} accounts
* Each **+0.25 point** of savings-rate premium: about {0.25 * rate_k:,.0f} accounts
* Each **extra $1M** of rival advertising: about {comp_total:,.0f} accounts ({comp_direct:,.0f} at once, {comp_brand:,.0f} through lower consideration)
""")
    if DETAIL:
        fig = go.Figure()
        fig.add_scatter(x=df.week, y=df.competitor_media_m, name="Rival banks' advertising", line=dict(color=GREY, width=1.5))
        fig.add_scatter(x=df.week, y=ours_m, name="Our advertising", line=dict(color=LONG_C, width=1.5))
        fig.update_layout(title="Weekly advertising, $M: rivals vs us", yaxis_tickprefix="$", yaxis_ticksuffix="M")
        add_events(fig, numbered=False)
        show(fig, 320)
        fig = go.Figure(go.Bar(x=df.week, y=df.signup_bonus, marker_color=PALETTE[3],
                               hovertemplate="%{x|%d %b %Y}: $%{y:,.0f} bonus<extra></extra>"))
        fig.update_layout(title="Our sign-up bonus offers ($): two a year, different amounts each time", yaxis_tickprefix="$")
        show(fig, 260, "closest")
    if ANALYST:
        with st.expander("For analysts: how price and competition are modelled", expanded=True):
            st.markdown(f"""
* The **sign-up bonus** enters the accounts equation like a channel, with carry-over and a saturation curve fitted by the
  same grid search, so the model can find the point of diminishing returns. Offers change size and timing every year,
  which is what makes the curve readable; a bonus that never changed could not be priced from history.
* The **savings-rate premium** (our rate minus the big-bank average) enters as a straight-line effect: {rate_k:,.0f} accounts
  per point. Cost assumes the premium is paid for a year on the opening deposits of all new accounts.
* **Rival advertising** ($M per week, from an ad-spend monitoring service) enters both equations: it lowers consideration
  ({model.brand.coefs['competitor_media_m']:+.2f} points per $1M) and accounts directly ({comp_direct:+,.0f} per $1M).
* Hidden truth for comparison: bonus curve max {BONUS_MAX_ACCOUNTS:,} accounts, half-way at ${BONUS_HALF_SAT}; rate
  premium {ACCOUNTS_PER_RATE_POINT} per point; rival ads {COMP_MEDIA_ACCOUNTS} accounts and {COMP_MEDIA_POINTS} points per $1M.
* A real pricing decision also needs a test: run two bonus levels in matched regions before changing it everywhere.
""")
    footer()


# ===========================================================================
# 8. WHERE THE NEXT DOLLAR WORKS HARDEST
# ===========================================================================
elif chapter == "Where the next dollar works hardest":
    by_mroi = roi.sort_values("mROI", ascending=False)
    grow, low = by_mroi.head(3).channel.tolist(), by_mroi.tail(2).channel.tolist()
    header(f"The next dollar works hardest in {', '.join(grow[:-1])} and {grow[-1]}",
           f"Past ROI tells us what worked; <b>marginal ROI</b> tells us where the <i>next</i> dollar should go. "
           f"Extra money returns the least in {' and '.join(low)}, either because they are close to saturation or "
           "because they are weak at driving accounts.")
    melted = roi.melt(id_vars="channel", value_vars=["ROI", "mROI"], var_name="Measure", value_name="value")
    melted["Measure"] = melted["Measure"].map({"ROI": "ROI: return on every $ spent so far",
                                               "mROI": "Marginal ROI: return on the next $"})
    order = by_mroi.channel.tolist()
    fig = px.bar(melted, y="channel", x="value", color="Measure", barmode="group", orientation="h",
                 category_orders={"channel": order},
                 color_discrete_map={"ROI: return on every $ spent so far": BASE_GREY,
                                     "Marginal ROI: return on the next $": LONG_C},
                 labels={"value": "$ returned per $1", "channel": ""})
    fig.add_vline(x=1, line_dash="dash", line_color=GREY, annotation_text="Break-even", annotation_position="bottom right")
    fig.update_layout(title="Channels ranked by the return on the next dollar", bargap=0.25)
    show(fig, 560, "closest")

    if DETAIL:
        table = roi[["channel", "spend_$M", "accounts", "cost_per_account_$", "revenue_$M", "ROI_short", "ROI", "mROI"]]
        table = table.assign(Stability=table.channel.map(STABILITY)).rename(columns={
            "channel": "Channel", "spend_$M": "Spend ($M)", "accounts": "Accounts", "cost_per_account_$": "Cost per account ($)",
            "revenue_$M": "Revenue ($M)", "ROI_short": "Short-term ROI", "ROI": "Total ROI", "mROI": "Marginal ROI"})
        st.dataframe(table.sort_values("Marginal ROI", ascending=False).style.format({
            "Spend ($M)": "{:,.1f}", "Accounts": "{:,.0f}", "Cost per account ($)": "{:,.0f}", "Revenue ($M)": "{:,.1f}",
            "Short-term ROI": "{:.2f}", "Total ROI": "{:.2f}", "Marginal ROI": "{:.2f}"}), hide_index=True, width="stretch")

        st.subheader("Response curves: where each channel sits on its curve")
        st.caption("The dot is today's average weekly spend. Steep at the dot = room to grow. Flat = close to saturation.")
        curves = response_curves(model, value_per_account)
        fig = make_subplots(rows=3, cols=4, subplot_titles=LABELS, horizontal_spacing=0.05, vertical_spacing=0.12)
        for i, ch in enumerate(CHANNELS):
            name = CHANNEL_LABELS[ch]
            r, c = divmod(i, 4)
            cdf = curves[curves.channel == name]
            fig.add_scatter(x=cdf["weekly_spend_$K"], y=cdf["weekly_revenue_$K"], name=name, row=r + 1, col=c + 1,
                            line=dict(color=COLORS[name], width=2), showlegend=False,
                            hovertemplate="$%{x:,.0f}K a week → $%{y:,.0f}K revenue<extra>" + name + "</extra>")
            cur = avg_spend[ch]
            fig.add_scatter(x=[cur], y=model.weekly_response(ch, [cur]) * value_per_account / 1000, mode="markers",
                            row=r + 1, col=c + 1, showlegend=False, name=f"{name} today",
                            marker=dict(color=INK, size=9, line=dict(color="white", width=2)),
                            hovertemplate="Today: $%{x:,.0f}K a week<extra></extra>")
        fig.update_annotations(font_size=12)
        fig.update_layout(title="Weekly revenue ($K) against weekly spend ($K); each panel has its own scale")
        show(fig, 640, "closest")
    else:
        st.caption("Switch *Detail level* to **Detailed** for the full ROI table and the response curves.")
    footer()


# ===========================================================================
# 9. PLAN & FORECAST
# ===========================================================================
elif chapter == "Plan & forecast":
    header(f"The recommended plan adds ≈ {uplift_accounts_yr:,.0f} accounts a year without spending more",
           "Try any plan here. The optimiser keeps the total budget fixed and moves each channel by at most ±50%, so the "
           "recommendation stays realistic. Creative quality can be changed too.")
    for ch in CHANNELS:  # sliders start at 0% change (= today's plan)
        st.session_state.setdefault(f"s_{ch}", 0)

    left, right = st.columns([1, 2])
    with left:
        if st.button("✨ Load the recommended plan", width="stretch", type="primary"):
            for ch in CHANNELS:
                st.session_state[f"s_{ch}"] = int(round((opt_plan[ch] / avg_spend[ch] - 1) * 100))
            st.session_state["exact_plan"] = dict(opt_plan)  # sliders show whole %, the plan keeps exact spends
        if st.button("↺ Reset to today's plan", width="stretch"):
            for ch in CHANNELS:
                st.session_state[f"s_{ch}"] = 0
            st.session_state.pop("exact_plan", None)
        score = st.select_slider("TV creative pre-test score next year", options=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
                                 key="tv_score")
        plan = {}
        for ch in CHANNELS:
            pct = st.slider(f"{CHANNEL_LABELS[ch]} (today ${avg_spend[ch]:,.0f}K/week)", -50, 50, key=f"s_{ch}",
                            format="%d%%")
            plan[ch] = avg_spend[ch] * (1 + pct / 100)
        # If the recommended plan is loaded and untouched, use its exact (same-total) spends
        exact = st.session_state.get("exact_plan")
        if exact and all(st.session_state[f"s_{c}"] == int(round((exact[c] / avg_spend[c] - 1) * 100)) for c in CHANNELS):
            plan = dict(exact)

    today = plan_outcome(model, avg_spend, value_per_account, creative_score=3.5)
    new = plan_outcome(model, plan, value_per_account, creative_score=score)
    with right:
        spend_today, spend_new = weekly_budget * 52 / 1000, sum(plan.values()) * 52 / 1000
        acc_today, acc_new = today.weekly_accounts.sum() * 52, new.weekly_accounts.sum() * 52
        rev_today, rev_new = today["weekly_revenue_$K"].sum() * 52 / 1000, new["weekly_revenue_$K"].sum() * 52 / 1000
        d_budget = spend_new - spend_today
        m1, m2, m3 = st.columns(3)
        m1.metric("Yearly media budget", f"${spend_new:,.1f}M",
                  "same as today" if abs(d_budget) < 0.25 else f"{d_budget:+,.1f}M vs today")
        m2.metric("Accounts from marketing / year", f"{acc_new:,.0f}", f"{acc_new - acc_today:+,.0f}")
        m3.metric("Marketing ROI", f"${rev_new / spend_new:.2f}", f"{rev_new / spend_new - rev_today / spend_today:+.2f}")
        st.caption("Long-run averages, once brand consideration has adjusted to the plan. 'Today' = current spend with an "
                   "average (3.5-star) TV ad.")

        comp = pd.DataFrame({"Channel": LABELS * 2, "Plan": ["Today"] * len(LABELS) + ["Your plan"] * len(LABELS),
                             "Weekly spend ($K)": [avg_spend[c] for c in CHANNELS] + [plan[c] for c in CHANNELS]})
        fig = px.bar(comp, x="Channel", y="Weekly spend ($K)", color="Plan", barmode="group",
                     color_discrete_map={"Today": BASE_GREY, "Your plan": LONG_C})
        fig.update_layout(title="Budget by channel", xaxis_title="")
        show(fig, 300, "closest")

        f_today = forecast_next_year(model, avg_spend, 3.5)
        f_new = forecast_next_year(model, plan, score)
        hist = df[df.week > df.week.max() - pd.Timedelta(weeks=52)]
        fig = go.Figure()
        fig.add_scatter(x=hist.week, y=hist.new_accounts, name="Last 12 months (actual)", line=dict(color=INK, width=2))
        fig.add_scatter(x=f_today.week, y=f_today.forecast_accounts, name="Forecast: today's plan",
                        line=dict(color=GREY, width=2, dash="dot"))
        fig.add_scatter(x=f_new.week, y=f_new.forecast_accounts, name="Forecast: your plan",
                        line=dict(color=LONG_C, width=2))
        fig.update_layout(title=f"Forecast for {df.week.max().year + 1}", yaxis_title="Accounts per week")
        show(fig, 320)
        st.caption("Next year repeats this year's campaign calendar at your budget levels. Rates stay at their latest level "
                   "and competitors behave like last quarter. A planning guide, not a promise.")
    footer()


# ===========================================================================
# 10. BUDGET REALLOCATION FORECAST
# ===========================================================================
elif chapter == "Budget reallocation forecast":
    st.session_state.setdefault("realloc_scenario", "Recommended")
    st.session_state.setdefault("realloc_hold", False)
    c1, c2 = st.columns([3, 2])
    with c1:
        scenario = st.segmented_control(
            "How far may any one channel move?", list(SCENARIOS), key="realloc_scenario",
            format_func=lambda s: f"{s} (±{SCENARIOS[s]:.0%})",
            help="The total budget never changes. A bolder scenario lets the model move more money, "
                 "but further from what we have seen in the data.") or "Recommended"
    with c2:
        st.write("")
        hold = st.toggle("Keep the *test first* channels at today's budget", key="realloc_hold",
                         help=f"Holds {', '.join(CHANNEL_LABELS[c] for c in CHANNELS if CHANNEL_LABELS[c] in UNCERTAIN)} "
                              "where they are until a geo test confirms the model.")
    held = tuple(c for c in CHANNELS if hold and CHANNEL_LABELS[c] in UNCERTAIN)
    r_plan = scenario_plan(model, weekly_budget, SCENARIOS[scenario], held)
    fc = scenario_forecast(model, tuple(r_plan[c] for c in CHANNELS))
    wk = fc["weekly"].assign(today_rev=lambda d: d.today_accounts * value_per_account / 1e6,
                             plan_rev=lambda d: d.plan_accounts * value_per_account / 1e6)
    gain_acc = float((wk.plan_accounts - wk.today_accounts).sum())
    gain_rev = gain_acc * value_per_account / 1e6
    flows = reallocation_flows(avg_spend, r_plan)
    moved_m = flows["weekly_$K"].sum() * 52 / 1000
    delta = {c: r_plan[c] - avg_spend[c] for c in CHANNELS}
    cut_names = [CHANNEL_LABELS[c] for c in sorted(CHANNELS, key=lambda c: delta[c]) if delta[c] < -0.5][:2]
    grow_names = [CHANNEL_LABELS[c] for c in sorted(CHANNELS, key=lambda c: -delta[c]) if delta[c] > 0.5][:2]
    next_year = df.week.max().year + 1
    ss_gain = (sum(float(model.weekly_response(c, r_plan[c], 3.5)) for c in CHANNELS)
               - today_out.weekly_accounts.sum()) * 52

    header(f"Moving ${moved_m:,.1f}M from {' and '.join(cut_names)} into {' and '.join(grow_names)} "
           f"wins ≈ ${gain_rev:,.1f}M more revenue from {next_year}'s new accounts",
           f"Same total budget, different mix. The model forecasts <b>{gain_acc:,.0f} extra new accounts</b> in {next_year} "
           f"(≈ {gain_acc / (today_out.weekly_accounts.sum() * 52):+.0%} on accounts driven by marketing). The gain builds through the year, because brand "
           f"effects take months to arrive.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Budget moved between channels", f"${moved_m:,.1f}M / yr",
              f"{moved_m / annual_budget_m:.0%} of the ${annual_budget_m:,.0f}M budget", delta_color="off", delta_arrow="off")
    k2.metric("Total media budget", f"${annual_budget_m:,.1f}M", "unchanged", delta_color="off", delta_arrow="off")
    k3.metric(f"Extra new accounts in {next_year}", f"+{gain_acc:,.0f}")
    k4.metric(f"Extra revenue, {next_year} accounts", f"+${gain_rev:,.1f}M",
              f"≈ ${ss_gain * value_per_account / 1e6:,.1f}M a year once fully built", delta_color="off", delta_arrow="off",
              help="First-year value of the extra accounts opened in the year (accounts × value per account). "
                   "Some of it is booked in the following year, since an account opened in December earns into next year.")

    left, right = st.columns(2, gap="large")
    with left:
        # Sankey: channels that give budget (left) -> channels that receive it (right)
        cuts = list(dict.fromkeys(flows["from"]))
        grows = list(dict.fromkeys(flows["to"]))
        nodes = [f"{CHANNEL_LABELS[c]}  −${-delta[c] * 52 / 1000:,.1f}M" for c in cuts] + \
                [f"{CHANNEL_LABELS[c]}  +${delta[c] * 52 / 1000:,.1f}M" for c in grows]
        node_col = [COLORS[CHANNEL_LABELS[c]] for c in cuts + grows]
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=nodes, color=node_col, pad=14, thickness=16, line=dict(color="white", width=2)),
            link=dict(source=[cuts.index(f) for f in flows["from"]],
                      target=[len(cuts) + grows.index(t) for t in flows["to"]],
                      value=flows["weekly_$K"] * 52 / 1000, color="rgba(143,143,143,0.30)",
                      hovertemplate="%{source.label} → %{target.label}<br>$%{value:,.2f}M a year<extra></extra>")))
        fig.update_layout(title="Money taken from (left) and given to (right), $M a year")
        show(fig, 400, "closest")
    with right:
        rev_delta = {c: fc["by_channel_accounts"][c] * value_per_account / 1e6 for c in CHANNELS}
        # Channels with almost no change are grouped, so every bar still adds up to the net gain
        order = sorted([c for c in CHANNELS if abs(rev_delta[c]) >= 0.05], key=lambda c: -rev_delta[c])
        small = sum(rev_delta[c] for c in CHANNELS if c not in order)
        xs = [CHANNEL_LABELS[c] for c in order] + (["Other (little or no change)"] if len(order) < len(CHANNELS) else [])
        ys = [rev_delta[c] for c in order] + ([small] if len(order) < len(CHANNELS) else [])
        fig = go.Figure(go.Waterfall(
            x=xs + ["Net gain"],
            y=ys + [gain_rev],
            measure=["relative"] * len(xs) + ["total"],
            increasing=dict(marker=dict(color=LONG_C)), decreasing=dict(marker=dict(color=BASE_GREY)),
            totals=dict(marker=dict(color=INK)), connector=dict(line=dict(color=GREY, width=1)),
            text=[f"{v:+.1f}" for v in ys] + [f"{gain_rev:+.1f}"], textposition="outside",
            cliponaxis=False, hovertemplate="%{x}: %{y:+$,.2f}M<extra></extra>"))
        fig.update_layout(title=f"Revenue impact by channel, {next_year} accounts ($M)", yaxis_title="$M", showlegend=False)
        show(fig, 400, "closest")
    st.caption("Cuts cost a little revenue (grey); the money earns more where it lands (orange). The net gain is the black bar. "
               "Freed budget is shared across the growing channels in proportion to how much each one grows.")

    month = wk.week.dt.to_period("M").dt.to_timestamp()
    mon = wk.groupby(month)[["today_rev", "plan_rev"]].sum()  # $M
    mon["gain"] = mon.plan_rev - mon.today_rev
    q = (wk.plan_rev - wk.today_rev).groupby(wk.week.dt.quarter).sum()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = go.Figure(go.Bar(x=mon.index, y=mon.gain, marker_color=LONG_C, name="Extra revenue",
                               hovertemplate="%{x|%b %Y}: +$%{y:,.2f}M<extra></extra>"))
        fig.update_layout(title=f"Extra revenue from accounts won each month, {next_year}", yaxis_title="$M per month",
                          yaxis_tickprefix="$", showlegend=False, bargap=0.25)
        show(fig, 340, "closest")
    with c2:
        fig = go.Figure(go.Scatter(x=mon.index, y=mon.gain.cumsum(), name="Extra revenue, cumulative", fill="tozeroy",
                                   line=dict(color=LONG_C, width=2), fillcolor="rgba(194,65,12,0.15)",
                                   hovertemplate="%{x|%b %Y}: +$%{y:,.2f}M<extra></extra>"))
        fig.update_layout(title="Extra revenue, running total", yaxis_title="$M, cumulative",
                          yaxis_tickprefix="$", showlegend=False)
        show(fig, 340)
    st.caption("Revenue is shown in the month the account is opened (its first-year value), the same convention as the "
               "rest of this review. It is the value won, not the revenue booked in that calendar month.")
    takeaway(f"Expect a slow start: Q1 adds ≈ ${q.iloc[0]:,.1f}M, Q4 ≈ ${q.iloc[-1]:,.1f}M. Ads have a memory and brand "
             f"consideration moves slowly, so judge the re-mix on the full year, not the first month (cuts to fast channels show at once, brand gains take months).")

    if DETAIL:
        st.subheader("By channel")
        tbl = pd.DataFrame({
            "Channel": LABELS,
            "Today ($M/yr)": [avg_spend[c] * 52 / 1000 for c in CHANNELS],
            "Reallocated ($M/yr)": [r_plan[c] * 52 / 1000 for c in CHANNELS],
            "Change": [r_plan[c] / avg_spend[c] - 1 for c in CHANNELS],
            f"Accounts in {next_year}": [fc["by_channel_accounts"][c] for c in CHANNELS],
            f"Revenue in {next_year} ($M)": [rev_delta[c] for c in CHANNELS],
            "Marginal ROI today": [roi.set_index("key").loc[c, "mROI"] for c in CHANNELS],
            "Estimate stability": [STABILITY[CHANNEL_LABELS[c]] for c in CHANNELS],
        }).sort_values("Change", ascending=False)
        st.dataframe(tbl.style.format({
            "Today ($M/yr)": "{:,.1f}", "Reallocated ($M/yr)": "{:,.1f}", "Change": "{:+.0%}",
            f"Accounts in {next_year}": "{:+,.0f}", f"Revenue in {next_year} ($M)": "{:+,.2f}",
            "Marginal ROI today": "${:.2f}"}), hide_index=True, width="stretch")
        compare = []
        for s, mc in SCENARIOS.items():
            p = scenario_plan(model, weekly_budget, mc, held)
            f = scenario_forecast(model, tuple(p[c] for c in CHANNELS))
            g = float((f["weekly"].plan_accounts - f["weekly"].today_accounts).sum())
            compare.append({"Scenario": f"{s} (±{mc:.0%})",
                            "Budget moved ($M/yr)": reallocation_flows(avg_spend, p)["weekly_$K"].sum() * 52 / 1000,
                            f"Extra accounts {next_year}": g, f"Extra revenue {next_year} ($M)": g * value_per_account / 1e6})
        st.markdown("#### Scenarios side by side")
        st.dataframe(pd.DataFrame(compare).style.format({
            "Budget moved ($M/yr)": "{:,.1f}", f"Extra accounts {next_year}": "{:+,.0f}",
            f"Extra revenue {next_year} ($M)": "{:+,.1f}"}), hide_index=True, width="stretch")
        st.caption("Bolder moves add less and less: once the best channels start to saturate, each extra dollar moved "
                   "earns less. The bold scenario also takes channels outside the spend levels seen in the data, "
                   "so it is the least certain.")
    else:
        st.caption("Switch *Detail level* to **Detailed** for the channel table and a side-by-side of the three scenarios.")
    if ANALYST:
        st.markdown(f"""
#### How the forecast is built
* **Plan:** the optimiser maximises total new accounts (short-term + brand) at a fixed total budget, moving each channel by
  at most the scenario's limit. *Test first* channels can be held at today's spend.
* **Calendar:** {next_year} repeats {next_year - 1}'s weekly flighting and campaign timing, scaled to each channel's new budget.
* **Carry-over:** adstock and brand consideration continue from the last weeks of history, so there is no jump on 1 January.
* **Outside factors:** interest rate stays at its latest level, competitor promotions as in the last quarter, holidays from the calendar, weather as in a typical year.
* **Split by channel:** both model stages add up channel by channel, so the net gain splits exactly into one piece per channel.
* **Revenue:** forecast accounts × ${value_per_account:,} first-year value per account (sidebar). TV assumes an average (3.5-star) ad.
* **Why year 1 < long run:** brand media builds consideration slowly and real campaigns come in bursts, which saturate more than
  an even spend. The long-run figure (≈ {ss_gain:,.0f} accounts a year) is the planner's steady-state view.
""")
    footer()


# ===========================================================================
# 11. RECOMMENDATIONS & DECISIONS
# ===========================================================================
elif chapter == "Recommendations & decisions":
    header("Re-mix, protect the brand, raise the creative bar, and test before the big moves",
           f"Together these add ≈ <b>{uplift_accounts_yr:,.0f} accounts and ${uplift_rev_yr:,.1f}M a year</b> from the re-mix "
           f"alone, plus ≈ {creative_gain_yr:,.0f} accounts if our TV ads move from average to top-scoring.")
    rec = pd.DataFrame({"Channel": LABELS,
                        "Budget move": [opt_plan[c] / avg_spend[c] - 1 for c in CHANNELS],
                        "Marginal ROI": [roi.set_index("key").loc[c, "mROI"] for c in CHANNELS]})
    rec["Estimate stability"] = rec.Channel.map(STABILITY)
    rec["Next step"] = np.where(rec["Estimate stability"] == "Unstable", "Test first",
                                np.where(rec["Budget move"].abs() < 0.1, "Hold", "Move, track vs plan"))
    rec = rec.sort_values("Budget move", ascending=False)

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        show(shift_chart("Recommended budget shift, same total budget"), 380, "closest")
    with c2:
        st.markdown("#### By channel")
        st.dataframe(rec.style.format({"Budget move": "{:+.0%}", "Marginal ROI": "${:.2f}"}),
                     hide_index=True, width="stretch")
        st.caption("Stability = how much the estimate moved when we re-ran the model on 6 re-simulated datasets "
                   "(see *How confident are we?*). Stable is not the same as proven: a stable estimate can still be "
                   "biased, so every move is tracked against plan and the big ones are worth a test.")

    st.markdown("""
#### Decisions and owners
| # | Decision | Owner | How we'll know it worked |
|---|---|---|---|
| 1 | Re-mix next year's budget as shown, starting with the most stable estimates | Media planning | Accounts per $ rise vs plan |
| 2 | Protect brand media; judge it on brand consideration *and* accounts, not this week's sales | CMO / Brand | Consideration trend in the tracker |
| 3 | Only air TV ads that score 3.5+ stars in pre-testing; brief for story-led creative | Creative / Agency | Pre-test scores vs in-market results |
| 4 | Geo-test the unstable channels before the full move, and the biggest stable moves soon after | Analytics | Test vs control regions |
| 5 | Refresh the model every quarter with one command; spend analyst time on insight | Analytics | Report ready the week data lands |
| 6 | Report marketing value across every business line; use B2B tracking and pipeline measures for Commercial and Capital Markets | CMO / Finance | One scorecard for all lines |
| 7 | Set the sign-up bonus near the best level in chapter 7, test two levels by region first; don't buy accounts with rate premiums | Product / Pricing | Net value per offer week |
""")
    footer()


# ===========================================================================
# 12. HOW CONFIDENT ARE WE?
# ===========================================================================
elif chapter == "How confident are we?":
    ho, n_ho = R["holdout"], R["holdout_weeks"]
    stab = R["stability"]
    agg = stab.groupby("channel").agg(lo=("estimated_ROI", "min"), hi=("estimated_ROI", "max"),
                                      mid=("estimated_ROI", "median"), true=("true_ROI", "mean"))
    agg = agg.loc[[c for c in LABELS if c in agg.index]].iloc[::-1]
    high = [c for c in LABELS if STABILITY.get(c) == "Stable"]
    low = [c for c in LABELS if STABILITY.get(c) == "Unstable"]
    header("Confident on the big calls, cautious on the small channels",
           f"The model predicts weeks it has never seen within {ho.metrics['sales_test']['mape']:.1f}% and finds the true "
           f"answer for the big channels ({', '.join(high)}). For {', '.join(low)} the estimates move around, so we test "
           "before we bet.")
    fig = go.Figure()
    for ch, r in agg.iterrows():
        fig.add_scatter(x=[r.lo, r.hi], y=[ch, ch], mode="lines", line=dict(color=COLORS[ch], width=6),
                        showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=agg.mid, y=agg.index, mode="markers", name="Median estimate",
                    marker=dict(color=INK, size=10, line=dict(color="white", width=2)),
                    hovertemplate="%{y}: median %{x:.2f}<extra></extra>")
    fig.add_scatter(x=agg.true, y=agg.index, mode="markers", name="True ROI",
                    marker=dict(symbol="diamond-open", color=INK, size=12, line=dict(width=2)),
                    hovertemplate="%{y}: true %{x:.2f}<extra></extra>")
    fig.update_layout(title="ROI estimates across 6 re-runs of the model (narrow bar = confident)",
                      xaxis_title="Total ROI ($ per $1)")
    show(fig, 380, "closest")
    st.caption("Because the data is synthetic, we know the true ROI (diamond). Each bar is the range of estimates when "
               "we re-simulate the data with different random noise and refit.")

    fig = go.Figure()
    fig.add_scatter(x=df.week, y=df.new_accounts, name="Actual", line=dict(color=INK, width=2))
    fig.add_scatter(x=df.week[-n_ho:], y=ho.sales.fitted[-n_ho:], name="Model prediction (weeks it never saw)",
                    line=dict(color=PALETTE[1], width=2.5))
    fig.add_vrect(x0=df.week.iloc[-n_ho], x1=df.week.iloc[-1], fillcolor="#f2f2f2", line_width=0, layer="below")
    fig.update_layout(title=f"Hold-out test: the last {n_ho} weeks were hidden from the model")
    show(fig, 300)

    if DETAIL and truth is not None:
        cmp_df = pd.DataFrame({
            "Channel": LABELS * 2, "Source": ["True (hidden)"] * len(LABELS) + ["Model estimate"] * len(LABELS),
            "Accounts per week": list(truth.true_total_per_week) + [contrib[c].mean() for c in LABELS]})
        fig = px.bar(cmp_df, y="Channel", x="Accounts per week", color="Source", barmode="group", orientation="h",
                     category_orders={"Channel": LABELS},
                     color_discrete_map={"True (hidden)": BASE_GREY, "Model estimate": LONG_C})
        fig.update_layout(title="Does the model find the true answer?", yaxis_title="", bargap=0.25)
        show(fig, 520, "closest")
    if DETAIL:
        st.markdown(f"""
**Common-sense checks:** each +1 point on the policy rate costs {-model.sales.coefs['interest_rate']:,.0f} accounts a week
(fewer mortgages); a holiday week costs {-model.sales.coefs['holiday_week']:,.0f}; full COVID-19 restrictions cost
{-model.sales.coefs['covid_restrictions']:,.0f} a week; each point of consumer confidence is worth
{model.sales.coefs['consumer_confidence']:,.0f}; search fades within about a week while
TV's brand effect lasts about {half_life(model.brand.media_params['tv']['decay']):.0f} weeks.

**The checklist we apply to any MMM, from a vendor or in-house:** out-of-sample accuracy · plausibility · stability ·
confounding · collinearity · calibration with experiments · long-term effects · uncertainty ranges.
""")
    footer()


# ===========================================================================
# 13. APPENDIX: METHOD
# ===========================================================================
else:
    header("Appendix: how the analysis was done",
           f"A transparent two-stage Marketing Mix Model on {N_YEARS} years of weekly data, checked against a known answer. "
           "Simple on purpose, so every number can be traced.")
    st.markdown(f"""
1. **Data:** {len(df)} weeks ({YEARS}) of new accounts, a brand-consideration survey, spend in {len(CHANNELS)} channels,
   TV creative scores, 4 campaigns, our sign-up bonus and savings rate, the Bank of Canada policy rate, holidays,
   competitor promotions and advertising, severe-weather days,
   COVID-19 restrictions, consumer confidence, new deposits and a monthly brand funnel tracker. All synthetic except the
   policy rate, the holiday calendar and the dates of the major external events.
2. **Media effects:** every channel gets *carry-over* (an ad keeps working for a while) and *diminishing returns*
   (each extra dollar works a little less hard). TV is weighted by creative quality.
3. **Brand equation:** brand consideration = base + slow-building effects of the brand channels ({", ".join(CHANNEL_LABELS[c] for c in BRAND_CHANNELS)}) + competitor promotions and advertising.
4. **Sales equation:** new accounts = baseline + trend + seasonality + rates + holidays + competitors (promotions and
   advertising) + weather + sign-up bonus (with diminishing returns) + savings-rate premium
   + COVID-19 restrictions + consumer confidence + k × consideration + short-term effects of all {len(CHANNELS)} channels.
5. **Business lines:** the same model, with the shared brand equation, also explains new small-business accounts,
   direct-investing clients (with a stock-market index) and insurance policies. Commercial Banking and Capital Markets
   are measured by other means.
6. **Outputs:** contributions, ROI and marginal ROI, response curves, an optimised budget split and a forecast.
7. **Checks:** hold-out test, recovery of the known truth, stability across 6 simulated datasets, creative residual check.

One command (`python src/run_pipeline.py`) refreshes all of it. The concepts are explained step by step on the
**Beginner's guide** page.
""")
    if DETAIL:
        params = pd.DataFrame([{
            "Channel": CHANNEL_LABELS[c],
            "Short-term carry-over": p["decay"],
            "Half-life (weeks)": round(half_life(p["decay"]), 1),
            "Half-saturation (× avg spend)": p["half_sat"],
            "Curve shape": p["shape"],
            "Max accounts / week": round(model.sales.coefs[c]),
            "Brand carry-over": model.brand.media_params[c]["decay"] if c in BRAND_CHANNELS else None,
        } for c, p in ((c, model.sales.media_params[c]) for c in CHANNELS)])
        st.dataframe(params, hide_index=True, width="stretch")
    st.markdown("#### How this compares with open-source MMM tools")
    st.markdown("""
| | This demo | Robyn (Meta) | Meridian (Google) | PyMC-Marketing |
|---|---|---|---|---|
| Approach | Two-stage regression, grid search | Ridge regression, evolutionary search (Nevergrad) | Bayesian, hierarchical by region | Bayesian |
| Adstock and saturation | Geometric + Hill | Geometric or Weibull + Hill | Geometric (and others) + Hill | Several options |
| Brand → sales link | Built in (stage A → stage B) | Not built in | Not built in | Can be custom-built |
| Uncertainty | Re-runs on simulated data | Many candidate models, pick on fit and plausibility | Credible intervals | Credible intervals |
| Calibration to lift tests | Manual | Yes | Yes (priors) | Yes (priors) |
| Best for | Teaching and explaining every step | Production MMM, fast iteration | Production MMM with regional data | Custom Bayesian models |

In production we would run one of these alongside a transparent model like this one, calibrate both with lift tests,
and trust the answers where they agree.
""")
    st.markdown("""
**Limitations:** MMM finds patterns shaped by assumptions, not proof of cause; it is strongest next to experiments.
Channels that always move together are hard to separate. Effects beyond about a year are only partly captured.
Production MMMs often add Bayesian priors, regional data and uncertainty ranges (for example Meridian, Robyn or PyMC-Marketing).
""")
    footer()
