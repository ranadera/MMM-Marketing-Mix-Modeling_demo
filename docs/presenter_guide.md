# Presenter guide: a 6-minute walk-through

A suggested talk track for presenting the app to marketing leaders. The numbers below come from the
default settings ($450 first-year revenue per account). If you change the inputs, read them off the app instead.

## Before you start

* Run `streamlit run app.py`. It opens on the **Executive story** page, at the **Executive summary**.
* Keep **Detail level** on *Executive* for senior leaders; switch to *Detailed* or *Analyst* when someone asks "how do you know?".
* Use the **next →** button at the bottom of each chapter to move through the story like a deck.
* If someone is new to MMM, the **Beginner's guide** page explains each concept in plain language.
* Say early: *"The bank is fictional and the data is synthetic, so we know the true answer and can check the model."*

## The talk track

Use the blue **toolbar** at the top of the page to jump to any chapter if someone asks a question out of order.
If asked what data is in the model, open **2 Scorecard**: it lists every data source, real or synthetic.

**1. Start with the answer (Executive summary, about 1 minute)**
> "Marketing drives about a third of our new accounts, and every dollar returns about $2.88.
> But if we only count this week's sales, that drops to $2.15. A quarter of marketing's value arrives later,
> through the brand. And if we re-mix the same budget, we can add about 20,500 accounts, or $9.2M, a year."

**2. Why the brand matters (chapter 4, about 1 minute)**
> "Each point of brand consideration is worth about 500 accounts a week. TV, Out-of-Home and Radio look
> average on short-term sales, but strong once we count what they do for the brand. If we judged them on
> short-term sales alone, we'd cut exactly the wrong things."

**3. Creative is a multiplier (chapter 5, about 1 minute)**
> "Our pre-test scores are not just a creative opinion: ads that scored higher consistently beat the model's
> expectations. Moving from an average ad to our best kind of ad is worth about 38,000 accounts a year for the
> same TV budget. Story-led ads beat rate-and-feature ads."

**4. Where to move the money, and what it is worth (chapter 8, about 1 minute)**
> "Same budget, different mix. We take about $9.6M a year out of Paid Search, Online Display and Branch Promotions,
> where the next dollar returns little, and put it into TV and Email. Next year that adds about 11,400 accounts, worth
> $5.1M in first-year revenue, rising to about $9.2M a year once the brand effect has fully built. Expect a slow first quarter:
> the cuts show at once, the brand gains take months."
Switch the scenario to *Cautious* and turn on *Keep the test first channels* to show the low-risk version.

**5. What to do (chapter 9, about 1 minute)**
> "Re-mix, don't cut. Raise the creative bar. Every move has a stability rating: we make the stable moves
> now, and for the channels flagged *test first* we run a geo experiment before the full move."

**6. Why you can trust it, and where you can't (chapter 10, about 1 minute)**
> "It predicts weeks it has never seen within half a percent. It finds the true answer for the big channels.
> And when we re-ran it on six simulated worlds, the small channels moved around a lot. That's exactly where
> we should test before we bet."

## Questions you may get, and short answers

**Why synthetic data?**
Real data is confidential, and synthetic data lets us check the method against a known answer. It is the same
idea you'd use to evaluate a vendor's model before trusting it.

**What external data is in the model?**
The Bank of Canada policy rate (real, public), the Canadian and US holiday calendar, competitor sign-up bonus activity
and weather (severe-weather days). Each storm day costs about 220 account openings, so January campaigns are not
blamed for the snow. Brand health comes from a weekly consideration tracker plus a monthly third-party style funnel
survey (awareness, consideration, preference). In a real project you would add the bank's own pricing and
product launches, macro data such as unemployment and housing starts, and search-trend data.

**How would you evaluate an MMM from a vendor or agency?**
Use the checklist in chapter 10 (*How confident are we?*): out-of-sample accuracy, plausibility, stability, confounding, collinearity,
calibration with experiments, long-term effects and uncertainty ranges. Ask for the hold-out results and for
how the model behaves when a quarter of data is added.

**What if the MMM and an experiment disagree?**
Trust the experiment for that specific question (it measures cause), then use it to recalibrate the model,
for example as a prior in a Bayesian MMM. Disagreement is a signal to investigate, not to pick a side.

**Why does the model use predicted consideration instead of the survey itself?**
Weekly survey samples are noisy. Putting a noisy measure straight into a regression makes its effect look
smaller than it really is (attenuation bias). Using the part of consideration that the model can explain avoids
that.

**How does behavioural science come in?**
People choose a bank at life moments (first job, first home, tax time). The brand that comes to mind first
wins (mental availability). That's why brand building pays back later, and why emotional, memorable creative
outperforms rational ads.

**How would you run this every quarter?**
One command (`python src/run_pipeline.py`) refreshes data, models and validation tests. In production the data
step would read from the warehouse, and the app would become the standing report, so analysts spend their time on
insight rather than rebuilding decks.

**What are the limitations?**
It is a simple, transparent model: no regional data, no Bayesian priors, and effects beyond about a year are only
partly captured. Small channels are uncertain. It shows patterns shaped by assumptions; experiments confirm cause.
