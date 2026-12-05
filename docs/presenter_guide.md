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

Use the orange **toolbar** at the top of the page to jump to any chapter if someone asks a question out of order.
If asked what data is in the model, open **2 Scorecard**: it lists every data source, real or synthetic.

**1. Start with the answer (Executive summary, about 1 minute)**
> "Over nine years, through COVID, the rate shock and the 2025 tariff and geopolitical shocks, marketing drove
> about 36% of our new accounts, and every dollar returned about $2.58. If we only count this week's sales, that
> drops to $2.06: a fifth of marketing's value arrives later, through the brand. And if we re-mix the same
> $90M budget, we can add about 37,000 accounts a year, worth about $16.6M in first-year revenue."

**1b. The outside world (chapter 1, 30 seconds)**
> "Look at spring 2020: accounts fell almost 30% when branches closed. The model measures COVID, rates, consumer
> confidence and weather separately, so marketing is neither blamed for the drop nor credited for the recovery."
Hover the diamonds on the timeline to name each event.

**2. Why the brand matters (chapter 4, about 1 minute)**
> "Each point of brand consideration is worth about 450 accounts a week. TV, Out-of-Home and Radio look
> average on short-term sales, but strong once we count what they do for the brand. If we judged them on
> short-term sales alone, we'd cut exactly the wrong things."

**2b. One brand, many businesses (chapter 5, about 1 minute)**
> "So far we've counted personal banking only. The same ads and the same brand also win small-business clients,
> investors and insurance customers. Counted across those lines, every marketing dollar returns about $3.60,
> not $2.58, and a quarter of TV's value lands outside personal banking. Commercial Banking and Capital Markets
> are a few large, relationship-led deals a year, so we don't force MMM there: we use a B2B brand tracker,
> pipeline measures and client reputation surveys instead."
Line values (first-year revenue per unit) are assumptions to agree with Finance; say so if asked.

**3. Creative is a multiplier (chapter 6, about 1 minute)**
> "Our pre-test scores are not just a creative opinion: ads that scored higher consistently beat the model's
> expectations. Moving from an average ad to our best kind of ad is worth about 35,000 accounts a year for the
> same TV budget. Story-led ads beat rate-and-feature ads."

**3b. Price and competition (chapter 7, about 1 minute)**
> "For a bank, price is the sign-up bonus and the savings rate. The bonus works, with diminishing returns, and we
> also pay it to people who'd have joined anyway, so it pays back best at about $375, which is roughly where our recent offers sit; going higher loses money.
> A higher savings rate is an expensive way to buy accounts. And when rivals add $1M a week of advertising, we lose
> about 355 accounts a week, partly through lower consideration, so share of voice matters."
Change the two inputs under the bonus chart live if someone challenges the customer value.

**4. Where to move the money, and what it is worth (chapter 10, about 1 minute)**
> "Same budget, different mix. We move about $13.5M a year out of Social, Sports Sponsorships, Paid Search, Display
> and Branch Promotions, where the next dollar returns little, and into TV, Radio & Audio, Out-of-Home, Email and Direct Mail.
> Next year that adds about 28,000 accounts, worth $12.6M in first-year revenue, rising to about $16.6M of first-year value a year once
> the brand effect has fully built. Expect a slow first quarter:
> the cuts show at once, the brand gains take months."
Switch the scenario to *Cautious* and turn on *Keep the test first channels* to show the low-risk version.

**5. What to do (chapter 11, about 1 minute)**
> "Re-mix, don't cut. Raise the creative bar. Every move has a stability rating: we make the stable moves
> now, and for the channels flagged *test first* we run a geo experiment before the full move."

**6. Why you can trust it, and where you can't (chapter 12, about 1 minute)**
> "It predicts weeks it has never seen within half a percent. It finds the true answer for the big channels.
> And when we re-ran it on six simulated worlds, the small channels moved around a lot. That's exactly where
> we should test before we bet."

## Questions you may get, and short answers

**Why not just use Robyn or Meridian?**
They're the right tools for production. This model is deliberately transparent so every number can be traced, and
it links media to brand consideration and then to sales, which those tools don't do out of the box. In practice
I'd run one of them alongside a model like this, calibrate both with lift tests, and trust the answers where they agree
(see the comparison table in the Method appendix).

**Why synthetic data?**
Real data is confidential, and synthetic data lets us check the method against a known answer. It is the same
idea you'd use to evaluate a vendor's model before trusting it.

**Why cut sports sponsorships if they build the brand?**
Be candid: chapter 12 shows the model *under*-estimates sponsorships (its estimate sits below the true value).
Sponsorships are seasonal, small and slow, which is exactly what MMM measures worst. Treat that cut as
"test first", and measure sponsorships with brand-lift studies, not MMM alone.

**What external data is in the model?**
The Bank of Canada policy rate (real, public), the Canadian and US holiday calendar, competitor sign-up bonus activity
weather (severe-weather days), COVID-19 restrictions and consumer confidence. The timeline marks the real dates of
the big shocks (pandemic, emergency rate cut, Ukraine invasion, inflation peak, rate peak, 2025 US tariffs, the June
2025 Israel-Iran war). Each storm day costs about 220 account openings, so January campaigns are not
blamed for the snow. Brand health comes from a weekly consideration tracker plus a monthly third-party style funnel
survey (awareness, consideration, preference). In a real project you would add the bank's own pricing and
product launches, macro data such as unemployment and housing starts, and search-trend data.

**How would you evaluate an MMM from a vendor or agency?**
Use the checklist in chapter 12 (*How confident are we?*): out-of-sample accuracy, plausibility, stability, confounding, collinearity,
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
