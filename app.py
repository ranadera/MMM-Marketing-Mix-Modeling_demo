"""
app.py - Streamlit storytelling app for the Maplecrest National Bank MMM demo.

Run with:   streamlit run app.py

The app is organised as chapters (pick them in the sidebar), so it can be
presented to marketing stakeholders like a story. An "audience" switch in the
sidebar changes the depth: Executive (headline only), Marketing team (default)
or Analyst (shows the technical detail).
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mmm_model import (  # noqa: E402
    BRAND_CHANNELS, CHANNEL_LABELS, CHANNELS, OUTSIDE_FACTORS, forecast_next_year,
    geometric_adstock, hill_saturation, optimise_budget, plan_outcome, response_curves,
)

BANK = "Maplecrest National Bank"

# ---------------------------------------------------------------------------
# Colours: one fixed colour per channel, used in every chart
# ---------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = {CHANNEL_LABELS[ch]: PALETTE[i] for i, ch in enumerate(CHANNELS)}
BASE_GREY, GREY, INK = "#d4d4d4", "#8f8f8f", "#191919"
SHORT_C, LONG_C = "#8dbbef", "#1b4f8f"   # short-term (light blue) vs long-term brand (dark blue)
LABELS = [CHANNEL_LABELS[c] for c in CHANNELS]

st.set_page_config(page_title=f"{BANK} | Marketing Mix Modeling", page_icon="🏦", layout="wide")


def style(fig: go.Figure, height: int = 380, hover: str = "x unified") -> go.Figure:
    """Same clean look for every chart."""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.18, title=None), hovermode=hover,
                      font=dict(color=INK, size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def show(fig, height=380, hover="x unified"):
    st.plotly_chart(style(fig, height, hover), width="stretch")


def half_life(decay: float) -> float:
    """Weeks until an ad's effect has halved."""
    return np.log(0.5) / np.log(decay) if decay > 0 else 0.0


# ---------------------------------------------------------------------------
# Data + model results (pre-computed by src/run_pipeline.py)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Fitting the models for the first time (about 30 seconds)...")
def load_results() -> dict:
    path = ROOT / "data" / "model_results.pkl"
    if not path.exists():
        import run_pipeline
        return run_pipeline.run()
    with open(path, "rb") as f:
        return pickle.load(f)


R = load_results()
model = R["main"]
df = model.data
avg_spend = {ch: df[ch].mean() for ch in CHANNELS}
weekly_budget = sum(avg_spend.values())
truth_path = ROOT / "data" / "true_parameters.csv"
truth = pd.read_csv(truth_path) if truth_path.exists() else None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title(f"🏦 {BANK}")
st.sidebar.caption("A Marketing Mix Modeling story. Fictional bank, synthetic data.")
CHAPTERS = [
    "★ The 60-second story",
    "1. What is MMM?",
    "2. MMM in the marketing strategy",
    "3. Meet the bank",
    "4. What drives new accounts?",
    "5. Brand: the long game",
    "6. Creative: the multiplier",
    "7. ROI & marginal ROI",
    "8. Budget planner & forecast",
    "9. Recommendations",
    "10. Can we trust the model?",
    "11. Behind the scenes",
]
chapter = st.sidebar.radio("Chapters", CHAPTERS)
st.sidebar.divider()
audience = st.sidebar.segmented_control("Who is in the room?", ["Executive", "Marketing", "Analyst"],
                                        default="Marketing")
ANALYST = audience == "Analyst"
EXEC = audience == "Executive"
value_per_account = st.sidebar.number_input(
    "Value of one new account ($, first-year revenue)", min_value=50, max_value=2000, value=450, step=25,
    help="Turns 'new accounts' into dollars. Change it to see how ROI moves.")
st.sidebar.caption("All names and numbers are invented for teaching purposes.")

roi = model.roi_table(value_per_account)
contrib = model.contributions()
media_accounts = contrib[LABELS].sum().sum()
media_share = media_accounts / df["new_accounts"].sum()
total_spend_k = df[CHANNELS].to_numpy().sum()
roi_short_all = roi["short_accounts"].sum() * value_per_account / 1000 / total_spend_k
roi_total_all = roi["accounts"].sum() * value_per_account / 1000 / total_spend_k
long_share = roi["long_accounts"].sum() / roi["accounts"].sum()


@st.cache_data
def best_plan(_m, budget):
    return optimise_budget(_m, budget)


opt_plan = best_plan(model, weekly_budget)
today_out = plan_outcome(model, avg_spend, value_per_account)
opt_out = plan_outcome(model, opt_plan, value_per_account)
uplift_accounts_yr = (opt_out.weekly_accounts.sum() - today_out.weekly_accounts.sum()) * 52
uplift_rev_yr = uplift_accounts_yr * value_per_account / 1e6


# Channels whose ROI moved a lot across the 6 simulated worlds (see chapter 10):
# any big move on these should be confirmed with an experiment first.
_stab = R["stability"].groupby("channel")["estimated_ROI"].agg(["min", "max", "median"])
UNCERTAIN = set(_stab.index[(_stab["max"] - _stab["min"]) / _stab["median"] > 0.8])


def shift_chart(title: str) -> go.Figure:
    """Bar chart of the optimiser's budget moves, flagging uncertain channels."""
    shift = pd.DataFrame({"Channel": LABELS, "Change": [opt_plan[c] / avg_spend[c] - 1 for c in CHANNELS]})
    shift = shift.sort_values("Change")
    text = [f"{v:+.0%}" + ("  · test first" if ch in UNCERTAIN else "") for ch, v in zip(shift.Channel, shift.Change)]
    fig = go.Figure(go.Bar(x=shift.Change, y=shift.Channel, orientation="h",
                           marker_color=[LONG_C if v >= 0 else BASE_GREY for v in shift.Change],
                           text=text, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.0%}<extra></extra>"))
    fig.update_layout(title=title, xaxis_tickformat="+.0%", xaxis_range=[-0.85, 0.85])
    return fig


def creative_table() -> pd.DataFrame:
    """Did each TV ad beat or miss expectations?

    We take the model that IGNORES creative quality and look at its errors
    (actual minus predicted) in the weeks each ad was on air. If pre-test scores
    mean something, high-scoring ads should beat that model and low-scoring ads
    should fall short of it.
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
# ★ THE 60-SECOND STORY (executive summary)
# ===========================================================================
if chapter == CHAPTERS[0]:
    st.title("The 60-second story")
    st.caption(f"{BANK} · four years of weekly data, {df.week.min():%b %Y} to {df.week.max():%b %Y} · "
               "fictional bank, synthetic data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("New accounts driven by marketing", f"{media_share:.0%}",
              help="The rest would open anyway: brand built over decades, branches, seasonality")
    c2.metric("Return on every $1 of marketing", f"${roi_total_all:.2f}",
              f"${roi_short_all:.2f} counting short-term only", delta_color="off")
    c3.metric("Value that comes from brand building", f"{long_share:.0%}",
              help="Accounts that arrive through higher brand consideration, weeks or months after the ad")
    c4.metric("Upside from re-mixing the same budget", f"+${uplift_rev_yr:,.1f}M / yr",
              f"+{uplift_accounts_yr:,.0f} accounts", delta_color="off")

    st.markdown(f"""
### What we found
1. **Marketing works, and it pays back.** Every dollar returns about **${roi_total_all:.2f}** in first-year revenue.
2. **Short-term measurement undersells brand media.** {long_share:.0%} of marketing's value arrives *later*, through
   higher brand consideration. TV, Out-of-Home and Radio look average on short-term sales, but strong once brand is counted.
3. **Creative quality is a multiplier.** Our best-rated TV ads did far more per dollar than our weakest ones.
4. **Some channels are full, some have room.** Moving money from saturated channels into those with headroom,
   *with the same total budget*, adds about **{uplift_accounts_yr:,.0f} accounts (≈ ${uplift_rev_yr:,.1f}M) a year**.
""")
    show(shift_chart("Where to move money (same total budget, each channel within ±50%)"), 360, "closest")
    st.caption("“Test first” = the model's estimate for this channel is less certain (see chapter 10), "
               "so confirm with a geo experiment before making the full move.")
    st.markdown("""
### What we'd do next
* **Re-mix, don't cut:** shift budget as above, and keep brand media funded; its payback is slower, not smaller.
* **Raise the creative bar:** only air TV that scores well in pre-testing; it is the cheapest "extra budget" we have.
* **Test the uncertain calls:** run geo experiments on the smaller channels before making big moves (see chapter 10).
""")
    st.info("Use the chapters on the left to walk through the full story, and the **Who is in the room?** switch to change the depth.")


# ===========================================================================
# 1. WHAT IS MMM?
# ===========================================================================
elif chapter == CHAPTERS[1]:
    st.title("What is Marketing Mix Modeling?")
    st.markdown("""
**Marketing Mix Modeling (MMM)** applies statistics (econometrics) to *historical* data to answer three
questions every marketer gets asked:

1. **What worked?** How much did each driver (TV, search, rates, seasons, competitors...) contribute?
2. **Was it worth it?** What did every dollar return (ROI), and what would the *next* dollar return (marginal ROI)?
3. **What should we do next?** What happens if we move budget around?

Think of it as a **recipe detective**: you taste the soup (total sales) and work out how much of the flavour came
from each ingredient, knowing that some ingredients take time to come through, and that too much of one stops helping.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Data needed", "2 to 4 years", "weekly results + spend", delta_color="off")
    c2.metric("Privacy", "No individual tracking", "uses totals, not cookies", delta_color="off")
    c3.metric("Covers", "All channels", "online and offline", delta_color="off")

    st.subheader("Idea 1: advertising has a memory (adstock)")
    st.markdown("A TV ad seen today still nudges people next week. The effect fades a little every week.")
    decay = st.slider("How much of the effect carries over to next week?", 0.0, 0.9, 0.6, 0.1)
    weeks = np.arange(20)
    burst = np.where((weeks >= 2) & (weeks <= 4), 100.0, 0.0)
    fig = go.Figure()
    fig.add_bar(x=weeks, y=burst, name="Spend (3-week TV burst)", marker_color=BASE_GREY)
    fig.add_scatter(x=weeks, y=geometric_adstock(burst, decay), name="Effect felt by customers",
                    line=dict(color=PALETTE[0], width=3))
    fig.update_layout(title=f"Spend stops in week 4, the effect lingers (half-life ≈ {half_life(decay):.1f} weeks)",
                      xaxis_title="Week")
    show(fig, 320)

    st.subheader("Idea 2: more is not always better (saturation)")
    st.markdown("The first dollars reach new people. Later dollars mostly reach people who have already seen the ad.")
    x = np.linspace(0, 3, 100)
    fig = go.Figure()
    fig.add_scatter(x=x, y=hill_saturation(x, 1.0, 1.0) * 100, name="Smooth curve (e.g. search)",
                    line=dict(color=PALETTE[1], width=3))
    fig.add_scatter(x=x, y=hill_saturation(x, 1.0, 2.5) * 100, name="S-curve (e.g. TV needs reach first)",
                    line=dict(color=PALETTE[0], width=3))
    fig.update_layout(title="Response to spend (% of the maximum possible effect)",
                      xaxis_title="Spend (multiple of today's level)", yaxis_title="% of max effect")
    show(fig, 320)

    st.subheader("Idea 3: separate marketing from everything else")
    st.markdown("""
Results move for many reasons that have nothing to do with ads: seasons, holidays, interest rates, competitors.
MMM puts them all in **one equation**, so marketing only gets credit for what it really did:

> **New accounts = Baseline + Seasonality + Interest rates + Holidays + Competitors + Brand consideration + Σ Media**
""")
    if ANALYST:
        with st.expander("For analysts: the maths", expanded=True):
            st.latex(r"\text{adstock}_t = (1-\lambda)\,(x_t + \lambda\,\text{adstock}_{t-1})")
            st.latex(r"\text{effect}_t = \beta \cdot \frac{\text{adstock}_t^{\,s}}{\text{adstock}_t^{\,s} + K^{s}}")
            st.markdown("λ = carry-over, K = half-saturation point, s = curve shape, β = maximum weekly effect. "
                        "λ, K and s are found by grid search; β by constrained least squares (β ≥ 0).")


# ===========================================================================
# 2. MMM IN THE MARKETING STRATEGY
# ===========================================================================
elif chapter == CHAPTERS[2]:
    st.title("Where MMM fits in the marketing strategy")
    st.markdown("MMM is one tool in the **measurement toolbox**. The tools answer different questions, "
                "and they are strongest when they tell **one story** together:")
    st.dataframe(pd.DataFrame({
        "Tool": ["Marketing Mix Modeling", "Brand tracking", "Creative pre-testing", "Experiments / geo lift tests",
                 "Multi-touch attribution"],
        "Question it answers": [
            "How should we split the total budget? What does each channel return?",
            "Do people know us, consider us, prefer us? Is that moving?",
            "Will this ad be noticed, remembered and linked to our brand?",
            "Did this specific activity *cause* extra results?",
            "Which digital clicks came before a conversion?"],
        "Time horizon": ["Quarterly / yearly planning", "Monthly to quarterly", "Before launch", "Per test",
                         "Daily optimisation"],
        "Sees offline media?": ["Yes", "Yes", "Yes", "Yes", "No"],
    }), hide_index=True, width="stretch")

    st.subheader("How the pieces connect in this demo")
    st.markdown("""
```
  Creative quality ──►  Media spend ──►  Brand consideration ──►  New accounts ──►  Revenue
   (pre-test score)      (8 channels)      (brand tracker)          (business KPI)
                              └──────────── short-term effect ─────────────┘
```
Brand tracking and creative testing usually live in separate reports. Here they feed **one model**, so we can say
how much a point of brand consideration, or a better ad, is worth in accounts and dollars.
""")
    st.subheader("The planning cycle")
    st.markdown("""
1. **Measure:** fit the MMM on the last 2 to 4 years of data.
2. **Learn:** which channels pay back, which are saturated, how long effects last, how much brand matters.
3. **Plan:** run budget scenarios and pick the best mix for next year.
4. **Test:** confirm surprising or uncertain results with experiments.
5. **Refresh:** update the model every quarter. In this project one command (`python src/run_pipeline.py`) does it.
""")
    st.subheader("Why MMM is back in fashion")
    st.markdown("""
* **1960s to 1990s:** consumer-goods companies use econometrics to plan TV and price promotions.
* **2000s to 2010s:** digital click tracking makes attribution the favourite.
* **2020s:** privacy rules and the loss of cookies and mobile IDs weaken user-level tracking. MMM only needs
  *aggregated* data, so it is back as a core, privacy-safe tool, with open-source options such as Google's Meridian,
  Meta's Robyn and PyMC-Marketing.
""")
    st.success("For a bank MMM is especially useful: much of the journey is **offline and slow**. People see a TV ad or a "
               "poster, and open an account weeks later, in a branch or in the app.")


# ===========================================================================
# 3. MEET THE BANK
# ===========================================================================
elif chapter == CHAPTERS[3]:
    st.title(f"Meet {BANK}")
    annual_budget = weekly_budget * 52 / 1000
    st.markdown(f"""
**{BANK} (MNB)** is a *fictional* Toronto-headquartered bank, sized like one of the ten largest retail banks in North
America, with customers in Canada and the US. The Chief Marketing Officer asks a simple question:

> *"We spend about **${annual_budget:,.0f} million a year** on acquisition and brand marketing, across eight channels and four
> big campaigns. What is actually bringing in new customers, what is it doing for our brand, and how should we spend next year?"*
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weeks of data", f"{len(df)}", f"{df.week.min():%b %Y} to {df.week.max():%b %Y}", delta_color="off")
    c2.metric("New accounts per week", f"{df.new_accounts.mean():,.0f}")
    c3.metric("Brand consideration", f"{df.brand_consideration.mean():.0f}%", "weekly tracker", delta_color="off")
    c4.metric("Marketing spend, 4 years", f"${total_spend_k / 1000:,.0f}M")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=df.week, y=df.new_accounts, line=dict(color=INK, width=2), name="Accounts"))
        fig.update_layout(title="Business KPI: new accounts opened per week", showlegend=False)
        show(fig, 300)
    with c2:
        fig = go.Figure(go.Scatter(x=df.week, y=df.brand_consideration, line=dict(color=LONG_C, width=2),
                                   name="Consideration"))
        fig.update_layout(title="Brand KPI: % who would consider MNB (weekly survey)", showlegend=False,
                          yaxis_ticksuffix="%")
        show(fig, 300)

    st.subheader("Where the money went")
    long_spend = df.melt(id_vars="week", value_vars=CHANNELS, var_name="key", value_name="spend")
    long_spend["Channel"] = long_spend["key"].map(CHANNEL_LABELS)
    fig = px.area(long_spend, x="week", y="spend", color="Channel", color_discrete_map=COLORS,
                  category_orders={"Channel": LABELS}, labels={"spend": "Weekly spend ($K)", "week": ""})
    fig.update_traces(line=dict(width=0.5))
    show(fig, 380)

    st.subheader("The moments that matter: why people pick a bank when they do")
    st.markdown("""
People rarely switch banks on a whim. Choices cluster around **life moments and triggers**, and the brand that
comes to mind first at that moment wins (behavioural scientists call this *mental availability*). MNB times its
campaigns around these moments, and the campaigns overlap, just like in real life:
""")
    campaigns = {
        "campaign_tax_season": ("Tax Season: savings & investments", "Search, Email, Branch"),
        "campaign_spring_mortgage": ("Spring Mortgage: first homes", "TV, Search, Radio"),
        "campaign_back_to_school": ("Back-to-School: student banking", "Social, Display, Out-of-Home"),
        "campaign_holiday_cashback": ("Holiday Cashback Card", "TV, Social, Email, Out-of-Home"),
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

    if not EXEC:
        st.subheader("Things outside marketing's control")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=df.week, y=df.interest_rate, line=dict(color=INK, width=2, shape="hv")))
            fig.update_layout(title="Bank of Canada policy rate, % (public data)", showlegend=False)
            show(fig, 280)
        with c2:
            fig = go.Figure(go.Scatter(x=df.week, y=df.competitor_promo_index, line=dict(color=INK, width=2)))
            fig.update_layout(title="Competitor sign-up bonus activity (0 = quiet, 1 = aggressive)", showlegend=False)
            show(fig, 280)
    if ANALYST:
        with st.expander("Raw data (what the analyst receives)"):
            st.dataframe(df, width="stretch", hide_index=True)


# ===========================================================================
# 4. WHAT DRIVES NEW ACCOUNTS?
# ===========================================================================
elif chapter == CHAPTERS[4]:
    st.title("What drives new accounts?")
    m = model.metrics["sales_fit"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Model explains", f"{m['r2']:.0%}", "of the week-to-week ups and downs", delta_color="off")
    c2.metric("Average error", f"{m['mape']:.1f}%", help="Mean absolute percentage error")
    c3.metric("Accounts driven by marketing", f"{media_share:.0%}")

    st.subheader("Step 1: check the model matches reality")
    fig = go.Figure()
    fig.add_scatter(x=df.week, y=df.new_accounts, name="Actual", line=dict(color=INK, width=2))
    fig.add_scatter(x=df.week, y=model.sales.fitted, name="Model", line=dict(color=PALETTE[1], width=2, dash="dot"))
    fig.update_layout(yaxis_title="Accounts per week")
    show(fig, 320)

    st.subheader("Step 2: split every week into its drivers")
    st.markdown("Grey is the **base**: accounts we would get with no marketing at all, including the effect of "
                "seasons, rates, holidays and competitors. Each colour on top is a channel (short + long-term).")
    stack = contrib[["week"] + LABELS].copy()
    stack.insert(1, "Base (no marketing)", contrib["Baseline"] + contrib[list(OUTSIDE_FACTORS.values())].sum(axis=1))
    order = ["Base (no marketing)"] + LABELS
    long_c = stack.melt(id_vars="week", value_vars=order, var_name="Driver", value_name="accounts")
    fig = px.area(long_c, x="week", y="accounts", color="Driver",
                  color_discrete_map={**COLORS, "Base (no marketing)": BASE_GREY},
                  category_orders={"Driver": order}, labels={"accounts": "Accounts per week", "week": ""})
    fig.update_traces(line=dict(width=0.5))
    show(fig, 440)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Step 3: accounts brought by each channel")
        totals = roi.sort_values("accounts")
        fig = go.Figure(go.Bar(x=totals.accounts, y=totals.channel, orientation="h",
                               marker_color=[COLORS[c] for c in totals.channel],
                               text=[f"{v / 1000:,.0f}K" for v in totals.accounts], textposition="outside",
                               hovertemplate="%{y}: %{x:,.0f} accounts<extra></extra>"))
        fig.update_layout(xaxis_title="New accounts over 4 years")
        show(fig, 360, "closest")
    with c2:
        st.subheader("What else moved accounts")
        st.markdown("Effect versus an average week (accounts per week):")
        eff = contrib[list(OUTSIDE_FACTORS.values())]
        fig = go.Figure(go.Bar(x=eff.max() - eff.min(), y=eff.columns, orientation="h", marker_color=GREY,
                               hovertemplate="%{y}: swing of %{x:,.0f} accounts/week<extra></extra>"))
        fig.update_layout(title="Size of the swing, best week vs worst week", xaxis_title="Accounts per week")
        show(fig, 300, "closest")
        st.caption(f"Each +1 point on the policy rate costs about {-model.sales.coefs['interest_rate']:,.0f} accounts "
                   "a week (fewer mortgages and loans).")
    top = roi.sort_values("accounts", ascending=False).iloc[0]
    st.success(f"**So what?** About {1 - media_share:.0%} of accounts come from the base, built over many years. Marketing "
               f"adds the other {media_share:.0%}, and **{top.channel}** is the single biggest driver.")


# ===========================================================================
# 5. BRAND: THE LONG GAME
# ===========================================================================
elif chapter == CHAPTERS[5]:
    st.title("Brand: the long game")
    k = model.k_brand
    tv_long_share = roi.set_index("key").loc["tv", "long_accounts"] / roi.set_index("key").loc["tv", "accounts"]
    st.markdown("""
Marketing works in **two speeds**, a finding made famous by Les Binet and Peter Field:

* **Short-term activation:** an ad reminds someone who is already looking, and they open an account this week.
* **Long-term brand building:** an ad makes MNB easier to think of and more liked, so when a life moment arrives
  (a new job, a first home), MNB comes to mind. This shows up first in the **brand tracker**, then in accounts, for months.

Our model links the two: brand media → **brand consideration** → **new accounts**.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("+1 point of consideration is worth", f"{k:,.0f} accounts / week",
              f"≈ ${k * 52 * value_per_account / 1e6:,.1f}M revenue a year", delta_color="off")
    c2.metric("Share of marketing value from brand", f"{long_share:.0%}")
    c3.metric("Share of TV's value that comes later", f"{tv_long_share:.0%}")

    st.subheader("Brand media move the brand tracker")
    cons_smooth = df["brand_consideration"].rolling(5, center=True, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(x=df.week, y=df.brand_consideration, name="Weekly survey (noisy)", mode="markers",
                    marker=dict(color=BASE_GREY, size=5))
    fig.add_scatter(x=df.week, y=cons_smooth, name="5-week average", line=dict(color=INK, width=2))
    fig.add_scatter(x=df.week, y=model.brand.fitted, name="Explained by brand media + competitors",
                    line=dict(color=LONG_C, width=2, dash="dot"))
    fig.update_layout(yaxis_title="% who would consider MNB", yaxis_ticksuffix="%")
    show(fig, 360)
    st.caption("A weekly survey of a few hundred people jumps around by chance. We smooth it, and the model uses the "
               "part of consideration it can explain, so random survey noise is not mistaken for a real change.")

    st.subheader("Short-term vs long-term value by channel")
    r = roi.sort_values("accounts")
    fig = go.Figure()
    fig.add_bar(x=r.short_accounts, y=r.channel, orientation="h", name="Short-term (within weeks)",
                marker_color=SHORT_C, hovertemplate="%{y}: %{x:,.0f}<extra>short-term</extra>")
    fig.add_bar(x=r.long_accounts, y=r.channel, orientation="h", name="Long-term (via brand)",
                marker_color=LONG_C, hovertemplate="%{y}: %{x:,.0f}<extra>long-term</extra>")
    fig.update_layout(barmode="stack", xaxis_title="New accounts over 4 years", bargap=0.35)
    show(fig, 380, "closest")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ROI: short-term only vs total")
        br = roi[roi.key.isin(BRAND_CHANNELS)]
        fig = go.Figure()
        fig.add_bar(x=br.channel, y=br.ROI_short, name="Short-term ROI", marker_color=SHORT_C)
        fig.add_bar(x=br.channel, y=br.ROI, name="Total ROI (incl. brand)", marker_color=LONG_C)
        fig.update_layout(barmode="group", yaxis_title="$ returned per $1")
        show(fig, 330, "closest")
    with c2:
        st.subheader("How long do effects last?")
        hl = pd.DataFrame([{"Channel": CHANNEL_LABELS[c],
                            "Short-term": half_life(model.sales.media_params[c]["decay"]),
                            "Brand": half_life(model.brand.media_params[c]["decay"])} for c in BRAND_CHANNELS])
        fig = go.Figure()
        fig.add_bar(x=hl.Channel, y=hl["Short-term"], name="Short-term effect", marker_color=SHORT_C)
        fig.add_bar(x=hl.Channel, y=hl["Brand"], name="Brand effect", marker_color=LONG_C)
        fig.update_layout(barmode="group", yaxis_title="Half-life (weeks)")
        show(fig, 330, "closest")
    st.success(f"**So what?** If we judged media on this week's sales alone, we would under-value brand channels and "
               f"cut them first. Counting the brand effect, overall marketing ROI rises from "
               f"**${roi_short_all:.2f} to ${roi_total_all:.2f}**. Brand building is a growth driver, it just pays back slower.")
    if ANALYST:
        with st.expander("For analysts: how the brand link is estimated", expanded=True):
            st.markdown(f"""
* **Stage A** regresses the 5-week-smoothed tracker on long-adstock brand media (decay grid 0.6 to 0.95) plus competitor activity.
  Fit: R² = {model.metrics['brand_fit']['r2']:.2f}.
* **Stage B** uses the *fitted* consideration from stage A as a regressor in the accounts model. Using the raw survey would
  bias the brand coefficient toward zero (**attenuation bias** from measurement error), a classic trap with tracking data.
* Long-term value of a channel = stage-A contribution (points) × {k:,.0f} accounts per point.
""")


# ===========================================================================
# 6. CREATIVE: THE MULTIPLIER
# ===========================================================================
elif chapter == CHAPTERS[6]:
    st.title("Creative: the multiplier")
    ct = creative_table()
    with_c, without_c = model.metrics["sales_fit"], R["no_creative"].metrics["sales_fit"]
    st.markdown("""
MNB pre-tests every TV ad and gives it a score from 1 to 5 stars. Two questions matter to the CMO:
**Does the pre-test score predict how well an ad works in market?** And **what is a better ad worth?**
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model error without creative scores", f"{without_c['mape']:.2f}%")
    c2.metric("Model error with creative scores", f"{with_c['mape']:.2f}%",
              f"{with_c['mape'] - without_c['mape']:+.2f} pts", delta_color="inverse")
    best, worst = ct.score.max(), ct.score.min()
    c3.metric(f"A {best}-star ad vs a {worst}-star ad", f"{best / worst:.1f}×",
              "working power per TV dollar", delta_color="off")
    st.caption("Adding the pre-test score makes the model clearly more accurate, so the score is telling us something real "
               "about in-market performance.")

    st.subheader("Did each TV ad beat expectations?")
    st.markdown("We take a version of the model that **ignores** creative quality and check, for the weeks each ad was "
                "on air, whether we opened more or fewer accounts than that model expected.")
    c1, c2 = st.columns([3, 2])
    with c1:
        corr = np.corrcoef(ct.score, ct.accounts_vs_expected)[0, 1]
        fig = go.Figure(go.Scatter(
            x=ct.score, y=ct.accounts_vs_expected, mode="markers+text", text=ct.tv_creative,
            # ads with the same score get their labels on opposite sides so they don't overlap
            textposition=[("middle left", "middle right")[k % 2] if n > 1 else "top center"
                          for k, n in zip(ct.groupby("score").cumcount(), ct.groupby("score")["score"].transform("size"))],
            marker=dict(size=14, color=LONG_C, line=dict(color="white", width=2)),
            customdata=ct["style"], hovertemplate="%{text}<br>%{customdata}<br>Score %{x}<br>"
                                                  "%{y:+,.0f} accounts/week vs expected<extra></extra>"))
        fig.add_hline(y=0, line_color=GREY, line_dash="dash")
        fig.update_layout(title=f"Higher pre-test score → beat expectations (correlation {corr:.2f})",
                          xaxis_title="Pre-test score (stars)", yaxis_title="Accounts per week vs expected",
                          xaxis_range=[1.5, 5], showlegend=False)
        show(fig, 420, "closest")
    with c2:
        by_style = ct.groupby("style")["accounts_vs_expected"].mean()
        fig = go.Figure(go.Bar(x=by_style.index, y=by_style.values,
                               marker_color=[LONG_C if v >= 0 else BASE_GREY for v in by_style.values],
                               text=[f"{v:+,.0f}" for v in by_style.values], textposition="outside"))
        fig.add_hline(y=0, line_color=GREY)
        fig.update_layout(title="Emotional vs rational ads", yaxis_title="Accounts per week vs expected",
                          showlegend=False)
        show(fig, 420, "closest")
    st.markdown("""
**Why would emotional, story-led ads work better?** Behavioural science gives a few reasons: people remember stories
and feelings far better than facts; emotion helps an ad get noticed at all; and a warm memory linked to the brand is what
comes back at the decision moment (the first home, the first paycheque). Rate-and-feature ads tend to be forgotten unless
the viewer is already shopping.
""")
    tv_now = avg_spend["tv"]
    acc_best = float(model.weekly_response("tv", tv_now, best)) * 52
    acc_avg = float(model.weekly_response("tv", tv_now, 3.5)) * 52
    st.success(f"**So what?** With the same TV budget (${tv_now * 52 / 1000:,.0f}M a year), moving from an average "
               f"3.5-star ad to a {best}-star ad would bring roughly **{acc_best - acc_avg:,.0f} more accounts a year** "
               f"(≈ ${(acc_best - acc_avg) * value_per_account / 1e6:,.1f}M). Better creative is the cheapest budget increase there is.")
    if ANALYST:
        with st.expander("For analysts: method and caveats", expanded=True):
            st.markdown("""
* TV enters both equations as *quality-weighted* spend: spend × (score ÷ average score).
* We compare it with a model that uses plain TV spend: lower error = evidence the score has predictive value.
* The chart above is a **residual check** on that plain-spend model: if creative did not matter, its errors would not
  line up with the pre-test score. The same pattern shows in the brand tracker (consideration vs expected).
* With 8 ads this is strong direction, not proof: each ad ran in a different season and at a different weight.
  Validate with a controlled test before using it to rank individual ads.
""")
            st.dataframe(ct.rename(columns={"tv_creative": "Creative", "tv_spend_k": "TV spend ($K)"}).round(2),
                         hide_index=True, width="stretch")


# ===========================================================================
# 7. ROI & MARGINAL ROI
# ===========================================================================
elif chapter == CHAPTERS[7]:
    st.title("Was it worth it? ROI and marginal ROI")
    st.markdown(f"""
* **ROI** = revenue from the accounts a channel brought (short + long-term) ÷ what we spent. *ROI of 2 = every $1 returned $2.*
* **Marginal ROI (mROI)** = what the **next** dollar would return at today's spend. Because of saturation, a channel can
  have a great ROI but a low mROI: it worked, but it is now "full". **Budget decisions should follow mROI.**
* One new account is worth **${value_per_account}** in first-year revenue (change it in the sidebar).
""")
    melted = roi.melt(id_vars="channel", value_vars=["ROI", "mROI"], var_name="Measure", value_name="value")
    melted["Measure"] = melted["Measure"].map({"ROI": "ROI (average, past)", "mROI": "mROI (next dollar)"})
    order = roi.sort_values("ROI", ascending=False).channel.tolist()
    fig = px.bar(melted, x="channel", y="value", color="Measure", barmode="group", category_orders={"channel": order},
                 color_discrete_map={"ROI (average, past)": PALETTE[0], "mROI (next dollar)": PALETTE[1]},
                 labels={"value": "$ returned per $1 spent", "channel": ""})
    fig.add_hline(y=1, line_dash="dash", line_color=GREY, annotation_text="Break-even")
    show(fig, 400, "closest")

    if not EXEC:
        table = roi[["channel", "spend_$M", "accounts", "cost_per_account_$", "revenue_$M", "ROI_short", "ROI", "mROI"]]
        table = table.rename(columns={
            "channel": "Channel", "spend_$M": "Spend ($M)", "accounts": "Accounts", "cost_per_account_$": "Cost per account ($)",
            "revenue_$M": "Revenue ($M)", "ROI_short": "Short-term ROI", "ROI": "Total ROI"})
        st.dataframe(table.sort_values("Total ROI", ascending=False).style.format({
            "Spend ($M)": "{:,.1f}", "Accounts": "{:,.0f}", "Cost per account ($)": "{:,.0f}", "Revenue ($M)": "{:,.1f}",
            "Short-term ROI": "{:.2f}", "Total ROI": "{:.2f}", "mROI": "{:.2f}"}), hide_index=True, width="stretch")

    st.subheader("Response curves: where each channel sits on its curve")
    st.markdown("The dot is today's average weekly spend. Steep at the dot = room to grow. Flat = extra money is mostly wasted.")
    curves = response_curves(model, value_per_account)
    pick = st.multiselect("Channels", LABELS, default=LABELS)
    fig = go.Figure()
    for ch in CHANNELS:
        name = CHANNEL_LABELS[ch]
        if name not in pick:
            continue
        cdf = curves[curves.channel == name]
        fig.add_scatter(x=cdf["weekly_spend_$K"], y=cdf["weekly_revenue_$K"], name=name,
                        line=dict(color=COLORS[name], width=2), legendgroup=name)
        cur = avg_spend[ch]
        fig.add_scatter(x=[cur], y=model.weekly_response(ch, [cur]) * value_per_account / 1000, mode="markers",
                        marker=dict(color=COLORS[name], size=11, line=dict(color="white", width=2)),
                        showlegend=False, legendgroup=name, name=f"{name} today")
    fig.update_layout(xaxis_title="Weekly spend ($K)", yaxis_title="Weekly revenue ($K), short + long-term")
    show(fig, 460, "closest")


# ===========================================================================
# 8. BUDGET PLANNER & FORECAST
# ===========================================================================
elif chapter == CHAPTERS[8]:
    st.title("Budget planner: what if we spend differently?")
    st.markdown("Move the sliders to change each channel's budget versus today, pick the quality of next year's TV "
                "creative, and compare. Or let the optimiser find the best split of the **same total budget**.")
    for ch in CHANNELS:  # sliders start at 0% change (= today's plan)
        st.session_state.setdefault(f"s_{ch}", 0)

    left, right = st.columns([1, 2])
    with left:
        if st.button("✨ Optimise (same total, each channel within ±50%)", width="stretch"):
            for ch in CHANNELS:
                st.session_state[f"s_{ch}"] = int(round((opt_plan[ch] / avg_spend[ch] - 1) * 100))
        if st.button("↺ Reset to today's plan", width="stretch"):
            for ch in CHANNELS:
                st.session_state[f"s_{ch}"] = 0
        score = st.select_slider("TV creative pre-test score next year", options=[2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
                                 value=3.5)
        plan = {}
        for ch in CHANNELS:
            pct = st.slider(f"{CHANNEL_LABELS[ch]} (today ${avg_spend[ch]:,.0f}K/week)", -50, 50, key=f"s_{ch}",
                            format="%d%%")
            plan[ch] = avg_spend[ch] * (1 + pct / 100)

    today = plan_outcome(model, avg_spend, value_per_account, creative_score=3.5)
    new = plan_outcome(model, plan, value_per_account, creative_score=score)
    with right:
        spend_today, spend_new = weekly_budget * 52 / 1000, sum(plan.values()) * 52 / 1000
        acc_today, acc_new = today.weekly_accounts.sum() * 52, new.weekly_accounts.sum() * 52
        rev_today, rev_new = today["weekly_revenue_$K"].sum() * 52 / 1000, new["weekly_revenue_$K"].sum() * 52 / 1000
        m1, m2, m3 = st.columns(3)
        d_budget = spend_new - spend_today
        m1.metric("Yearly media budget", f"${spend_new:,.1f}M",
                  "same as today" if abs(d_budget) < 0.25 else f"{d_budget:+,.1f}M vs today")
        m2.metric("Accounts from marketing / year", f"{acc_new:,.0f}", f"{acc_new - acc_today:+,.0f}")
        m3.metric("Marketing ROI", f"{rev_new / spend_new:.2f}", f"{rev_new / spend_new - rev_today / spend_today:+.2f}")
        st.caption("'Today' = current average spend with an average (3.5-star) TV creative.")

        comp = pd.DataFrame({"Channel": LABELS * 2, "Plan": ["Today"] * 8 + ["Your plan"] * 8,
                             "Weekly spend ($K)": [avg_spend[c] for c in CHANNELS] + [plan[c] for c in CHANNELS]})
        fig = px.bar(comp, x="Channel", y="Weekly spend ($K)", color="Plan", barmode="group",
                     color_discrete_map={"Today": BASE_GREY, "Your plan": PALETTE[0]})
        fig.update_layout(title="Budget by channel", xaxis_title="")
        show(fig, 320, "closest")

        st.subheader(f"Forecast for {df.week.max().year + 1}")
        f_today = forecast_next_year(model, avg_spend, 3.5)
        f_new = forecast_next_year(model, plan, score)
        hist = df[df.week > df.week.max() - pd.Timedelta(weeks=52)]
        fig = go.Figure()
        fig.add_scatter(x=hist.week, y=hist.new_accounts, name="Last 12 months (actual)", line=dict(color=INK, width=2))
        fig.add_scatter(x=f_today.week, y=f_today.forecast_accounts, name="Forecast: today's plan",
                        line=dict(color=GREY, width=2, dash="dot"))
        fig.add_scatter(x=f_new.week, y=f_new.forecast_accounts, name="Forecast: your plan",
                        line=dict(color=PALETTE[0], width=2))
        fig.update_layout(yaxis_title="Accounts per week")
        show(fig, 330)
        st.caption("Next year repeats this year's campaign calendar at your budget levels. Interest rates stay at their latest "
                   "level and competitors behave like last quarter. A planning guide, not a promise.")
        st.caption("The three numbers above are long-run averages (once brand consideration has fully adjusted to the plan); "
                   "the forecast line shows how the year unfolds week by week.")


# ===========================================================================
# 9. RECOMMENDATIONS
# ===========================================================================
elif chapter == CHAPTERS[9]:
    st.title("Recommendations for the CMO")
    by_mroi = roi.sort_values("mROI", ascending=False)
    grow, cut = by_mroi.head(3).channel.tolist(), by_mroi.tail(2).channel.tolist()
    best_roi = roi.sort_values("ROI", ascending=False).iloc[0]
    uplift = opt_out.weekly_accounts.sum() / today_out.weekly_accounts.sum() - 1
    best_note = (", and it still has room to grow" if best_roi.channel in grow
                 else ", but it is close to saturation, so more money there returns less")
    st.markdown(f"""
### The story in five sentences
1. About **{media_share:.0%}** of new accounts come from marketing; the rest is MNB's base (brand, branches, seasons).
2. **{long_share:.0%} of marketing's value arrives later, through brand consideration**, so short-term reports undersell
   brand media.
3. **{best_roi.channel}** pays back the most per dollar (ROI {best_roi.ROI:.1f}){best_note}.
4. **{', '.join(grow)}** have the most headroom: their *next* dollar returns the most. **{' and '.join(cut)}** return the least.
5. Re-mixing the **same total budget** adds about **{uplift:+.0%}** marketing-driven accounts,
   ≈ **{uplift_accounts_yr:,.0f} accounts and ${uplift_rev_yr:,.1f}M of revenue a year**.
""")
    show(shift_chart("Suggested budget shift (same total budget)"), 360, "closest")
    st.markdown("""
### Actions
| # | Action | Owner | How we'll know it worked |
|---|---|---|---|
| 1 | Re-mix next year's budget along the chart above | Media planning | Accounts per $ rise vs plan |
| 2 | Protect brand media; judge it on brand consideration *and* accounts, not this week's sales | CMO / Brand | Consideration trend in the tracker |
| 3 | Only air TV ads that score 3.5+ stars in pre-testing; prefer story-led creative | Creative / Agency | Pre-test scores vs in-market efficiency |
| 4 | Geo-test the "test first" channels before the full move (see chapter 10) | Analytics | Test vs control regions |
| 5 | Refresh the model every quarter with one command; spend analyst time on insight | Analytics | Report ready the week data lands |
""")


# ===========================================================================
# 10. CAN WE TRUST THE MODEL?
# ===========================================================================
elif chapter == CHAPTERS[10]:
    st.title("Can we trust the model?")
    st.markdown("""
Before anyone moves budget on the back of a model, we should **pressure-test it**, whether it is built in-house or
by a vendor. Here are four tests, and a checklist we can use on any MMM.
""")
    ho, n_ho = R["holdout"], R["holdout_weeks"]
    st.subheader(f"Test 1: predict {n_ho} weeks the model has never seen")
    fig = go.Figure()
    fig.add_scatter(x=df.week, y=df.new_accounts, name="Actual", line=dict(color=INK, width=2))
    fig.add_scatter(x=df.week[:-n_ho], y=ho.sales.fitted[:-n_ho], name="Model (training weeks)",
                    line=dict(color=GREY, width=1.5, dash="dot"))
    fig.add_scatter(x=df.week[-n_ho:], y=ho.sales.fitted[-n_ho:], name="Model (hidden weeks)",
                    line=dict(color=PALETTE[1], width=2.5))
    fig.add_vrect(x0=df.week.iloc[-n_ho], x1=df.week.iloc[-1], fillcolor="#f2f2f2", line_width=0, layer="below")
    show(fig, 320)
    st.caption(f"Error on the hidden weeks: {ho.metrics['sales_test']['mape']:.1f}% "
               f"(vs {ho.metrics['sales_fit']['mape']:.1f}% on the weeks it learned from). Similar = not just memorising.")

    if truth is not None:
        st.subheader("Test 2: does it find the true answer?")
        st.markdown("Because we **synthesised** the data, we know the real effect of every channel. This is a powerful way "
                    "to check any modelling approach before trusting it with real data.")
        cmp_df = pd.DataFrame({
            "Channel": LABELS * 2,
            "Source": ["True (hidden)"] * 8 + ["Model estimate"] * 8,
            "Accounts per week": list(truth.true_total_per_week) + [contrib[c].mean() for c in LABELS]})
        fig = px.bar(cmp_df, x="Channel", y="Accounts per week", color="Source", barmode="group",
                     color_discrete_map={"True (hidden)": BASE_GREY, "Model estimate": PALETTE[0]})
        fig.update_layout(xaxis_title="")
        show(fig, 340, "closest")

    st.subheader("Test 3: is the answer stable?")
    st.markdown("We simulated **6 more worlds** with the same true effects but different random noise, and refitted the "
                "model each time. Wide ranges mean *don't bet big without an experiment*.")
    stab = R["stability"]
    agg = stab.groupby("channel").agg(lo=("estimated_ROI", "min"), hi=("estimated_ROI", "max"),
                                      mid=("estimated_ROI", "median"), true=("true_ROI", "mean"))
    agg = agg.loc[[c for c in LABELS if c in agg.index]].iloc[::-1]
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
    fig.update_layout(xaxis_title="Total ROI ($ per $1), range across 6 simulated worlds")
    show(fig, 380, "closest")
    widest = (agg.hi - agg.lo).sort_values(ascending=False).index[:2].tolist()
    biased = agg.index[(agg.true < agg.lo) | (agg.true > agg.hi)].tolist()
    msg = (f"Big, steady channels such as TV and Paid Search are measured well. The widest ranges are {widest[0]} and "
           f"{widest[1]}: good candidates for a geo experiment before moving a lot of money.")
    if biased:
        msg += (f" For {', '.join(biased)} the true value sits outside every estimate: a consistent bias, which only an "
                "experiment (not more modelling) would reveal.")
    st.caption(msg)

    st.subheader("Test 4: do the assumptions make business sense?")
    st.markdown(f"""
* Interest rates: +1 point = **{model.sales.coefs['interest_rate']:,.0f}** accounts/week. Direction makes sense (fewer mortgages).
* Holidays: **{model.sales.coefs['holiday_week']:,.0f}** accounts in a holiday week. Branches are quieter, so this makes sense.
* Carry-over: search fades in about a week, while TV's brand effect lasts **{half_life(model.brand.media_params['tv']['decay']):.0f} weeks**.
  That is consistent with what we know about these channels.
""")
    st.subheader("The checklist for any MMM, from a vendor or in-house")
    st.markdown("""
1. **Out-of-sample accuracy:** does it predict weeks it hasn't seen?
2. **Plausibility:** do the signs, sizes and carry-over periods make business sense?
3. **Stability:** do results jump around when you add a quarter of data or change a setting?
4. **Confounding:** are seasonality, pricing, rates and competitors controlled for, or is media taking their credit?
5. **Collinearity:** were channels always bought together? If so, the split between them is a guess.
6. **Calibration:** do results agree with experiments and lift tests? If not, which one do we believe, and why?
7. **Long-term effects:** does it count brand building, or only short-term sales?
8. **Uncertainty:** are ranges shown, not just single numbers?
""")


# ===========================================================================
# 11. BEHIND THE SCENES
# ===========================================================================
else:
    st.title("Behind the scenes")
    st.subheader("How the project works")
    st.markdown("""
```
src/generate_data.py  ->  data/bank_mmm_weekly.csv   (synthetic "world" with a known answer)
src/mmm_model.py      ->  adstock, saturation, two-stage regression, ROI, optimiser, forecast
src/run_pipeline.py   ->  fits all models + validation tests -> data/model_results.pkl
app.py                ->  this storytelling app
```
**One command refreshes everything** (`python src/run_pipeline.py`), so a quarterly refresh is a re-run, not a rebuild.
""")
    st.subheader("The model in four steps")
    st.markdown("""
1. **Transform spend** with *adstock* (carry-over) and *saturation* (diminishing returns). TV is weighted by creative quality.
2. **Brand equation:** brand consideration = base + slow-building effects of TV, Out-of-Home, Social and Radio + competitors.
3. **Sales equation:** new accounts = baseline + trend + seasonality + rates + holidays + competitors
   + k × (consideration) + fast effects of all 8 channels.
4. **Use the equations:** split results into drivers, compute ROI/mROI, draw response curves, optimise the budget, forecast.
""")
    if not EXEC:
        params = pd.DataFrame([{
            "Channel": CHANNEL_LABELS[c],
            "Short-term carry-over": p["decay"],
            "Half-life (weeks)": round(half_life(p["decay"]), 1),
            "Half-saturation (× avg spend)": p["half_sat"],
            "Curve shape": p["shape"],
            "Max accounts / week": round(model.sales.coefs[c]),
            "Brand carry-over": model.brand.media_params[c]["decay"] if c in BRAND_CHANNELS else None,
        } for c, p in model.sales.media_params.items()])
        st.dataframe(params, hide_index=True, width="stretch")
    st.subheader("Limitations")
    st.markdown("""
* MMM finds **patterns shaped by assumptions**, not proof of cause. It is strongest next to experiments.
* Channels that always move together are hard to separate.
* Effects beyond about a year (long-term brand equity) are only partly captured.
* A simple, transparent model like this one is great for learning. Production MMMs often add Bayesian priors,
  regional data and uncertainty ranges (for example Meridian, Robyn or PyMC-Marketing).
""")
    st.subheader("Glossary")
    st.markdown("""
* **KPI:** the outcome we explain (new accounts per week).
* **Brand consideration:** % of people who would consider MNB for their next bank product (from a survey tracker).
* **Baseline:** accounts we would get with no marketing.
* **Adstock / carry-over / half-life:** how long an ad's effect lasts.
* **Saturation:** the point where more spend adds little.
* **ROI / mROI:** average return per dollar / return on the next dollar.
* **Response curve:** how results change with spend for one channel.
* **Hold-out test:** hide recent weeks, then check the model predicts them.
* **Attenuation bias:** a noisy input (like a small survey) makes its effect look smaller than it is.
""")
