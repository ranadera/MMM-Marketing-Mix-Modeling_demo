"""
beginners_guide.py - Marketing Mix Modeling explained in simple terms.

A separate page from the executive story. Each tab is one short lesson with a
plain-language explanation, an everyday analogy and (where useful) a small
interactive chart. No maths is needed to follow it.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mmm_model import geometric_adstock, hill_saturation
from ui_common import BANK, BASE_GREY, INK, LONG_C, PALETTE, SHORT_C, half_life, show

st.sidebar.markdown("### 🎓 Beginner's guide")
st.sidebar.caption("Marketing Mix Modeling in simple terms. Go through the tabs from left to right, "
                   "then open the **Executive story** page to see it applied.")

st.title("Marketing Mix Modeling, explained simply")
st.markdown(f"This guide explains the ideas behind the **Executive story** for {BANK} (a fictional bank). "
            "No statistics background needed: each tab is a short lesson with an everyday example.")

tabs = st.tabs([
    "1 · MMM in one minute",
    "2 · The building blocks",
    "3 · Ads have a memory",
    "4 · More isn't always better",
    "5 · Two speeds: sales & brand",
    "6 · ROI vs marginal ROI",
    "7 · Moving budget & forecasting",
    "8 · How the model learns",
    "9 · Where MMM fits",
    "10 · Reading the charts",
    "11 · Glossary & quiz",
])


for _k in ("bg_season", "bg_tv", "bg_search"):  # toggles start switched on
    st.session_state.setdefault(_k, True)
st.session_state.setdefault("bg_decay", 0.6)


def toy_weeks(n=52):
    return np.arange(1, n + 1)


# ---------------------------------------------------------------------------
# 1. MMM IN ONE MINUTE
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("MMM in one minute")
    st.markdown("""
Imagine you run a bakery. Sales went up this month. Was it the flyers you handed out, the new sign, the sunny
weather, or the fact that the shop next door closed? **Marketing Mix Modeling (MMM)** is a way of answering that
kind of question with data.

It looks at **several years of weekly history (this demo uses nine)**: how much was sold, how much was spent on each type of advertising,
and everything else that was going on (seasons, holidays, prices, competitors, weather). Then it works out how much of the
sales each of those things explains.
""")
    c1, c2, c3 = st.columns(3)
    c1.info("**1. What worked?**\n\nHow much did TV, search, social... each bring in?")
    c2.info("**2. Was it worth it?**\n\nHow much did each dollar return?")
    c3.info("**3. What next?**\n\nWhere should next year's money go?")
    st.markdown("""
#### Why companies use it
* It covers **every channel**, including TV, radio, posters and branches, which click-tracking cannot see.
* It needs only **totals**, not personal data, so it respects privacy.
* It separates marketing from **everything else** that moves sales, so marketing gets fair credit, no more, no less.

#### A useful analogy: the recipe detective
You taste a soup (total sales) and work out how much of the flavour came from each ingredient (each channel). Some
ingredients take time to come through (*ads have a memory*), and adding too much of one stops helping
(*more isn't always better*). The next tabs explain both ideas.
""")

# ---------------------------------------------------------------------------
# 2. THE BUILDING BLOCKS
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("The building blocks: sales are a stack of layers")
    st.markdown("""
MMM sees each week's sales as a **stack of layers**:

* **Baseline:** what you would sell with no advertising at all (loyal customers, your branches, your reputation).
* **Seasonality and outside factors:** busy and quiet times of year, holidays, interest rates, competitors, weather.
* **Marketing:** the extra sales each channel adds on top.

Switch the layers on and off below to see how each one shapes the total. (A made-up example, not the bank's data.)
""")
    w = toy_weeks()
    base = np.full(len(w), 1000.0)
    season = 180 * np.sin(2 * np.pi * (w - 5) / 52)
    tv_spend = np.where(((w > 8) & (w < 16)) | ((w > 40) & (w < 48)), 100.0, 0.0)
    tv = 300 * hill_saturation(geometric_adstock(tv_spend, 0.6), 50, 1.5)
    search = 120 + 40 * np.sin(w / 3)
    c1, c2, c3 = st.columns(3)
    show_season = c1.toggle("Seasonality", key="bg_season")
    show_tv = c2.toggle("TV campaigns", key="bg_tv")
    show_search = c3.toggle("Paid search", key="bg_search")
    # Seasonality goes up AND down, so it reshapes the baseline layer instead of stacking on top of it
    base_layer = ("Baseline + seasonality", base + season) if show_season else ("Baseline", base)
    layers = [(base_layer[0], base_layer[1], BASE_GREY, True),
              ("TV campaigns", tv, PALETTE[1], show_tv), ("Paid search", search, PALETTE[0], show_search)]
    fig = go.Figure()
    for name, vals, color, on in layers:
        if on:
            fig.add_scatter(x=w, y=vals, name=name, stackgroup="one", mode="lines",
                            line=dict(width=0.5, color=color), fillcolor=color)
    fig.update_layout(title="Weekly sales = baseline + seasonality + marketing", xaxis_title="Week",
                      yaxis_title="Sales")
    show(fig, 360)
    st.success("**The key idea:** the model's job is to work out how thick each layer is, every week. "
               "The thickness of a marketing layer is that channel's **contribution**.")

# ---------------------------------------------------------------------------
# 3. ADSTOCK
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Ads have a memory (adstock)")
    st.markdown("""
You see a bank's TV ad on Monday. You don't open an account that day, but two weeks later, when you're thinking about
a mortgage, the name comes back to you. **The ad kept working after it stopped airing.**

MMM captures this with **adstock** (also called *carry-over*): each week, the ad keeps a share of last week's effect.
Move the slider to see what different memories look like.
""")
    decay = st.slider("Share of the effect that carries over to the next week", 0.0, 0.9, step=0.1, key="bg_decay")
    weeks = np.arange(20)
    burst = np.where((weeks >= 2) & (weeks <= 4), 100.0, 0.0)
    fig = go.Figure()
    fig.add_bar(x=weeks, y=burst, name="Money spent (a 3-week TV burst)", marker_color=BASE_GREY)
    fig.add_scatter(x=weeks, y=geometric_adstock(burst, decay), name="Effect on customers",
                    line=dict(color=PALETTE[1], width=3))
    fig.update_layout(title=f"The ads stop in week 4, but the effect lingers (half-life ≈ {half_life(decay):.1f} weeks)",
                      xaxis_title="Week")
    show(fig, 330)
    st.markdown("""
* **Short memory (0 to 0.2):** search ads, email. People act right away or not at all.
* **Long memory (0.5 and up):** TV, posters, brand campaigns. The effect builds and fades slowly.

**Half-life** = how many weeks until half the effect is gone. It's an easy way to compare channels.
""")

# ---------------------------------------------------------------------------
# 4. SATURATION
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("More isn't always better (saturation)")
    st.markdown("""
The first $100K on a channel reaches lots of new people. By the tenth $100K, most people have already seen the ad
several times, so each extra dollar does less. This is called **saturation** or **diminishing returns**.

Think of watering a plant: the first glass helps a lot, the fifth glass mostly runs out of the pot.
""")
    x = np.linspace(0, 3, 100)
    shape = st.radio("Curve type", ["Smooth (e.g. search)", "S-shaped (e.g. TV needs reach first)"], horizontal=True)
    s = 1.0 if shape.startswith("Smooth") else 2.5
    point = st.slider("Spend level (1.0 = today)", 0.1, 3.0, 1.0, 0.1)
    y = hill_saturation(x, 1.0, s) * 100
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, name="Result", line=dict(color=PALETTE[1], width=3))
    fig.add_scatter(x=[point], y=hill_saturation([point], 1.0, s) * 100, mode="markers", name="You are here",
                    marker=dict(size=13, color=INK, line=dict(color="white", width=2)))
    fig.update_layout(title="Result vs spend (% of the most this channel could ever deliver)",
                      xaxis_title="Spend (multiple of today's level)", yaxis_title="% of maximum result")
    show(fig, 330, "closest")
    slope = (hill_saturation([point + 0.05], 1.0, s)[0] - hill_saturation([point], 1.0, s)[0]) / 0.05 * 100
    st.info(f"At this spend level, each extra 0.1× of spend adds about **{slope * 0.1:.1f} percentage points** of result. "
            "Move the dot to the right and watch that number shrink: that is saturation.")

# ---------------------------------------------------------------------------
# 5. TWO SPEEDS
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Two speeds: sales now, brand later")
    st.markdown("""
Advertising works in two ways at once:

* **Fast (activation):** it reminds people who are already shopping. *"I need a credit card, oh, that bank has cashback."*
  The account opens within days.
* **Slow (brand building):** it makes the bank easier to think of and more liked. Nothing happens today, but months
  later, at a life moment (a first job, a first home), that bank comes to mind first.

Researchers Les Binet and Peter Field showed that the best results come from **both together**. A business that only
measures the fast effect will under-value brand advertising and cut it first.
""")
    w = toy_weeks(60)
    spend = np.where(w <= 8, 100.0, 0.0)
    fast = 100 * hill_saturation(geometric_adstock(spend, 0.2), 60, 1.0)
    slow = 100 * hill_saturation(geometric_adstock(spend, 0.9), 25, 1.0)
    fig = go.Figure()
    fig.add_bar(x=w, y=spend / 2, name="Ad spend (8-week campaign)", marker_color=BASE_GREY)
    fig.add_scatter(x=w, y=fast, name="Fast effect: accounts opened now", line=dict(color=SHORT_C, width=3))
    fig.add_scatter(x=w, y=slow, name="Slow effect: brand consideration", line=dict(color=LONG_C, width=3))
    fig.update_layout(title="Same campaign, two very different time patterns", xaxis_title="Week",
                      yaxis_title="Effect (index)")
    show(fig, 340)
    st.markdown("""
**How we measure the slow effect:** a **brand tracker** is a regular survey asking people, for example, *"Would you
consider this bank for your next product?"*. The model links ads → consideration → accounts, so brand building gets
credit in dollars.

**A caution about surveys:** a weekly survey of a few hundred people jumps around by chance. We smooth it before using
it, so random noise isn't mistaken for a real change.
""")

# ---------------------------------------------------------------------------
# 6. ROI VS MARGINAL ROI
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("ROI vs marginal ROI: the most useful idea for budgets")
    st.markdown("""
* **ROI (return on investment)** = money made ÷ money spent, looking at **everything spent so far**.
  ROI of 3 means every $1 brought back $3.
* **Marginal ROI (mROI)** = what the **next** dollar would bring back.

Because of saturation, these two can be very different. A channel can have a great ROI (it worked well overall)
but a poor marginal ROI (it is now "full"). **Budgets should follow marginal ROI**: move money from channels where
the next dollar returns little to channels where it returns a lot.
""")
    st.subheader("Worked example")
    c1, c2 = st.columns([1, 2])
    with c1:
        spend_k = st.slider("Weekly spend on a channel ($K)", 20, 400, 200, 10)
        max_rev, half = 1500.0, 150.0
        rev = max_rev * spend_k / (spend_k + half)
        rev_next = max_rev * (spend_k + 1) / (spend_k + 1 + half)
        st.metric("Revenue per week", f"${rev:,.0f}K")
        st.metric("ROI (all money so far)", f"${rev / spend_k:.2f} per $1")
        st.metric("Marginal ROI (the next $1)", f"${rev_next - rev:.2f} per $1")
    with c2:
        xs = np.linspace(0, 400, 200)
        fig = go.Figure()
        fig.add_scatter(x=xs, y=max_rev * xs / (xs + half), name="Revenue", line=dict(color=PALETTE[1], width=3))
        fig.add_scatter(x=[spend_k], y=[rev], mode="markers", name="Your spend",
                        marker=dict(size=13, color=INK, line=dict(color="white", width=2)))
        fig.update_layout(title="As spend rises, ROI stays decent but the next dollar returns less and less",
                          xaxis_title="Weekly spend ($K)", yaxis_title="Weekly revenue ($K)")
        show(fig, 360, "closest")
    st.success("**Try it:** push spend up to $400K. ROI still looks fine, but marginal ROI drops well below ROI. "
               "That money would work harder in another channel.")

# ---------------------------------------------------------------------------
# 7. MOVING BUDGET & FORECASTING
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("Moving budget between channels, and forecasting the result")
    st.markdown("""
Once we know each channel's response curve, a budget decision becomes simple: **take money from where the next
dollar returns little, and give it to where the next dollar returns a lot.** The total budget stays the same.

Think of watering two plants. One is already soaked: more water does almost nothing. The other is dry: the same
water makes a big difference. Moving the watering can is free, and the garden does better.

A **forecast** is then just the model run forwards: we feed it next year's plan (and assumptions for rates,
holidays and competitors) and it predicts the new accounts, week by week.
""")
    st.subheader("Try it: move money from a full channel to one with room")
    c1, c2 = st.columns([1, 2])
    def rev(x, m, h):  # a tiny response curve: revenue for weekly spend x
        return m * x / (x + h)

    max_a, half_a, spend_a = 1200.0, 60.0, 300.0   # channel A: saturated
    max_b, half_b, spend_b = 1500.0, 250.0, 100.0  # channel B: room to grow
    with c1:
        move = st.slider("Move this much per week from A to B ($K)", 0, 150, 60, 10, key="bg_move")
        lost = rev(spend_a, max_a, half_a) - rev(spend_a - move, max_a, half_a)
        won = rev(spend_b + move, max_b, half_b) - rev(spend_b, max_b, half_b)
        st.metric("Revenue lost in channel A", f"−${lost:,.0f}K / week")
        st.metric("Revenue gained in channel B", f"+${won:,.0f}K / week")
        st.metric("Net change, same total budget", f"{'+' if won >= lost else '−'}${abs(won - lost):,.0f}K / week", f"{(won - lost) * 52 / 1000:+,.1f}M a year")
    with c2:
        xs = np.linspace(0, 450, 200)
        fig = go.Figure()
        for name, m_, h_, s0, s1, col in [("Channel A (nearly full)", max_a, half_a, spend_a, spend_a - move, "#8f8f8f"),
                                          ("Channel B (room to grow)", max_b, half_b, spend_b, spend_b + move, LONG_C)]:
            fig.add_scatter(x=xs, y=rev(xs, m_, h_), name=name, line=dict(color=col, width=3))
            fig.add_scatter(x=[s0, s1], y=[rev(s0, m_, h_), rev(s1, m_, h_)], mode="markers+lines", showlegend=False,
                            line=dict(color=INK, width=1, dash="dot"),
                            marker=dict(size=[9, 13], color=["white", INK], line=dict(color=INK, width=2)),
                            hovertemplate="$%{x:,.0f}K → $%{y:,.0f}K revenue<extra></extra>")
        fig.update_layout(title="Hollow dot = today, solid dot = after the move",
                          xaxis_title="Weekly spend ($K)", yaxis_title="Weekly revenue ($K)")
        show(fig, 360, "closest")
    st.success("**Notice:** the first dollars moved gain the most. Move too much and channel B starts to fill up too, "
               "so the net gain levels off. That is why the planner limits how far any channel can move.")

    st.subheader("Why the gain arrives slowly")
    st.markdown("""
Ads have a memory (tab 3), and brand consideration changes slowly. So if you change the plan on 1 January, the full
effect does not show up on 2 January. It **builds over the following weeks and months**. A good forecast includes this
ramp-up, which is why the first-year gain in the *Budget reallocation forecast* chapter is smaller than the long-run gain.
""")
    weeks_ = np.arange(0, 53)
    fast = 1 - 0.5 ** weeks_          # short-term effect: builds in a few weeks
    slow = 1 - 0.9 ** weeks_          # brand effect: builds over months
    fig = go.Figure()
    fig.add_scatter(x=weeks_, y=0.6 * fast + 0.4 * slow, name="Weekly gain from the new plan", line=dict(color=LONG_C, width=3))
    fig.add_hline(y=1, line_dash="dash", line_color="#8f8f8f", annotation_text="Full long-run gain")
    fig.update_layout(title="The gain from a re-mix ramps up over the year", xaxis_title="Weeks after the change",
                      yaxis_title="Share of the full gain", yaxis_tickformat=".0%", yaxis_range=[0, 1.08],
                      showlegend=False)
    show(fig, 300)
    st.info("**A forecast is a planning guide, not a promise.** It assumes the future looks like the past (similar rates, "
            "competitors and campaign calendar). That is why big moves are confirmed with a test.")


# ---------------------------------------------------------------------------
# 8. HOW THE MODEL LEARNS
# ---------------------------------------------------------------------------
with tabs[7]:
    st.header("How the model learns")
    st.markdown("""
The core technique is **regression**: drawing the line that best fits the data. Here is the idea with one channel.
Each dot is one week: how much was spent, and how many accounts opened.
""")
    rng = np.random.default_rng(1)
    spend = rng.uniform(0, 200, 60)
    accounts = 2000 + 6 * spend + rng.normal(0, 150, 60)
    slope, intercept = np.polyfit(spend, accounts, 1)
    xs = np.linspace(0, 200, 50)
    fig = go.Figure()
    fig.add_scatter(x=spend, y=accounts, mode="markers", name="One week", marker=dict(color=PALETTE[1], size=8))
    fig.add_scatter(x=xs, y=intercept + slope * xs, name="Best-fit line", line=dict(color=INK, width=2))
    fig.update_layout(title="Regression finds the line that best fits the weeks", xaxis_title="Ad spend ($K)",
                      yaxis_title="Accounts opened")
    show(fig, 340, "closest")
    st.markdown(f"""
* Where the line starts (**{intercept:,.0f}** accounts at zero spend) is the **baseline**.
* How steep it is (**{slope:.1f}** accounts per $1K) is the channel's **effect**.

A real MMM does the same thing with **all channels and outside factors at once**, after applying memory (tab 3) and
saturation (tab 4) to the spend.

#### The trap the model avoids: confusing timing with cause
Suppose we always advertise in spring, and people also buy more homes in spring. A naive analysis would give the ads
credit for the spring rush. Because MMM includes **seasonality, interest rates, holidays and competitors** in the same
equation, the ads only get credit for what happens *beyond* those effects.

#### How we know the model is any good
1. **Hold-out test:** hide the most recent months, let the model predict them, compare with what really happened.
2. **Common sense:** do the effects make sense? (Higher interest rates should mean fewer mortgages, not more.)
3. **Stability:** re-run it with slightly different data; good results don't jump around.
4. **Experiments:** for big decisions, test for real, for example by switching a channel off in a few regions.
""")

# ---------------------------------------------------------------------------
# 9. WHERE MMM FITS
# ---------------------------------------------------------------------------
with tabs[8]:
    st.header("Where MMM fits in the marketing strategy")
    st.markdown("MMM is one tool in the **measurement toolbox**. Each tool answers a different question, and they work "
                "best when they tell **one story** together.")
    st.dataframe(pd.DataFrame({
        "Tool": ["Marketing Mix Modeling", "Brand tracking", "Creative pre-testing", "Experiments / geo tests",
                 "Multi-touch attribution"],
        "In plain words": [
            "Which channels earn their money, and how should we split the budget?",
            "Do people know us, consider us, like us? Is it changing?",
            "Will this ad be noticed, remembered and linked to our brand?",
            "Did this specific activity really cause extra sales?",
            "Which online clicks happened before someone signed up?"],
        "How often": ["Quarterly / yearly", "Monthly", "Before each ad launches", "Per test", "Daily"],
        "Sees TV, radio, posters?": ["Yes", "Yes", "Yes", "Yes", "No"],
    }), hide_index=True, width="stretch")
    st.markdown("""
#### The yearly cycle
**Measure** (fit the model) → **Learn** (what works, what's full, how long effects last) → **Plan** (choose next year's
mix) → **Test** (check surprising results with experiments) → **Refresh** (update every quarter).

#### A short history
* **1960s to 1990s:** soap, cereal and soft-drink makers use it to plan TV and price promotions.
* **2000s to 2010s:** online click tracking becomes the favourite way to measure marketing.
* **2020s:** privacy rules and the end of third-party cookies make click tracking harder. MMM, which needs only totals,
  comes back as a core tool, now with free open-source versions from Google (Meridian) and Meta (Robyn).

#### Why it matters for a bank
Choosing a bank is a slow, often offline decision. People see an ad, think about it for weeks, and open the account in
a branch or app. That journey is exactly what MMM is built to measure.
""")

# ---------------------------------------------------------------------------
# 10. READING THE CHARTS
# ---------------------------------------------------------------------------
with tabs[9]:
    st.header("How to read the charts in the Executive story")
    guide = [
        ("Stacked area: 'new accounts split into what drove them'",
         "The grey bottom layer is the base (what we'd get with no marketing). Each coloured layer on top is one "
         "channel. Thicker layer = more accounts from that channel that week."),
        ("Short-term vs long-term bars",
         "Light orange = accounts that opened within weeks of the ad. Dark orange = accounts that came later through higher "
         "brand consideration. Brand channels have big dark-orange parts."),
        ("Pre-test score vs in-market result",
         "Each dot is one TV ad. Dots above the dashed line beat expectations; dots below fell short. If dots rise "
         "from left to right, the pre-test score predicts real-world results."),
        ("ROI vs marginal ROI bars",
         "Grey = return on all money spent so far. Dark orange = return on the next dollar. Budget should flow toward "
         "channels with long dark-orange bars."),
        ("Response curves",
         "One curve per channel: how revenue changes as weekly spend changes. The dot is today. Steep at the dot = "
         "room to grow; flat = saturated."),
        ("Budget shift bars",
         "How much each channel's budget should move, with the same total. 'Test first' means the model is less sure, "
         "so confirm with an experiment before the full move."),
        ("Confidence ranges",
         "Each bar is the range of ROI estimates when the model is re-run on slightly different data. Narrow bar = "
         "confident. The diamond is the true answer (we know it because the data is made up)."),
    ]
    for title, text in guide:
        with st.expander(title):
            st.write(text)

# ---------------------------------------------------------------------------
# 11. GLOSSARY & QUIZ
# ---------------------------------------------------------------------------
with tabs[10]:
    st.header("Glossary")
    st.dataframe(pd.DataFrame([
        ("KPI", "The result we want to explain. Here: new accounts per week."),
        ("Baseline", "What we'd get with no marketing at all."),
        ("Contribution", "How many accounts a channel (or factor) brought in."),
        ("Adstock / carry-over", "An ad keeps working for a while after it airs."),
        ("Half-life", "Weeks until half of an ad's effect has faded."),
        ("Saturation", "Each extra dollar does a bit less than the one before."),
        ("Response curve", "A chart of results vs spend for one channel."),
        ("ROI", "Money made ÷ money spent, for everything spent so far."),
        ("Marginal ROI (mROI)", "What the next dollar would bring back. Use this for budget moves."),
        ("Brand consideration", "% of people who would consider the brand, from a regular survey."),
        ("Control variables", "Non-marketing factors in the model: seasons, rates, holidays, competitors, weather."),
        ("Regression", "The statistical method that finds the best-fitting line through the data."),
        ("Reallocation", "Moving budget between channels while keeping the total the same."),
        ("Forecast", "Running the model forwards with a future plan to predict results."),
        ("Hold-out test", "Hide recent weeks, then check the model can predict them."),
        ("Synthetic data", "Made-up data with a known true answer, used to test a method safely."),
    ], columns=["Term", "Meaning"]), hide_index=True, width="stretch")

    st.header("Quick quiz")
    quiz = [
        ("A channel has an ROI of 4 but a marginal ROI of 0.8. What should we do?",
         ["Spend more there: ROI is 4!", "Hold or trim it: the next dollar returns less than it costs",
          "Switch it off completely"], 1,
         "Right. The channel worked well overall, but it's saturated: the next $1 only brings back $0.80."),
        ("Sales rise every spring, and we also advertise most in spring. How does MMM avoid giving the ads all the credit?",
         ["It ignores spring", "It includes seasonality in the same equation", "It only uses online data"], 1,
         "Right. Seasonality is in the model, so ads only get credit for what happens beyond the usual spring rise."),
        ("Why do brand channels like TV look weak in short-term sales reports?",
         ["Because TV doesn't work", "Because much of their effect arrives months later, through the brand",
          "Because TV is too expensive to measure"], 1,
         "Right. A big part of TV's value comes later, through higher brand consideration."),
        ("We move budget from a full channel to one with room. Why is the first-year gain smaller than the long-run gain?",
         ["The model is wrong", "Ads have a memory and brand builds slowly, so the gain ramps up over months",
          "Because the total budget went down"], 1,
         "Right. Effects carry over and brand consideration moves slowly, so the full gain takes time to arrive."),
    ]
    score = 0
    for i, (q, options, correct, explain) in enumerate(quiz):
        ans = st.radio(f"**Q{i + 1}. {q}**", options, index=None, key=f"quiz_{i}")
        if ans is not None:
            if options.index(ans) == correct:
                st.success(explain)
                score += 1
            else:
                st.warning("Not quite. Have another look at tabs 3 to 7.")
    answered = sum(st.session_state.get(f"quiz_{i}") is not None for i in range(len(quiz)))
    if answered == len(quiz):
        st.metric("Your score", f"{score} / {len(quiz)}")
        if score == len(quiz):
            st.balloons()
