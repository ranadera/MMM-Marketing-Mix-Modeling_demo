"""
run_pipeline.py
===============
One command refreshes everything the app needs (this is how recurring MMM
reporting can be automated instead of rebuilt by hand every quarter):

    python src/run_pipeline.py

Steps
-----
1. Generate (or, in real life, load) the weekly data
2. Fit the main model
3. Fit a "hold-out" model on all but the last 26 weeks, to test it on unseen weeks
4. Fit a model WITHOUT creative quality, to test whether pre-test scores add value
5. Stability test: simulate 6 more "worlds" with the same true effects but
   different random noise, refit, and see how much the ROI estimates move
6. Fit the same model to the other business lines (business banking, direct
   investing, insurance), which share the brand and the media
7. Save all results to data/model_results.pkl, which the Streamlit app loads
"""

import os
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data  # noqa: E402
from mmm_model import BUSINESS_LINES, fit_bank_mmm  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HOLDOUT_WEEKS = 26
LINE_CONTROLS = {"new_investing_clients": ("market_index",)}  # investing sign-ups follow the stock market


def run() -> dict:
    t0 = time.time()
    print("1/6 Generating synthetic data...")
    generate_data.main()
    df = pd.read_csv(DATA_DIR / "bank_mmm_weekly.csv", parse_dates=["week"])

    print("2/6 Fitting the main model...")
    main = fit_bank_mmm(df)
    print("3/6 Hold-out test (last 26 weeks hidden)...")
    holdout = fit_bank_mmm(df, fit_rows=len(df) - HOLDOUT_WEEKS)
    print("4/6 Model without creative quality...")
    no_creative = fit_bank_mmm(df, use_creative=False)

    print("5/6 Stability test on 6 simulated worlds...")
    stability = stability_test(seeds=range(11, 17))

    print("6/6 Other business lines...")
    lines = {"new_accounts": main}
    for kpi in BUSINESS_LINES:
        if kpi != "new_accounts":
            lines[kpi] = fit_bank_mmm(df, kpi=kpi, extra_controls=LINE_CONTROLS.get(kpi, ()))

    results = {"main": main, "holdout": holdout, "no_creative": no_creative,
               "holdout_weeks": HOLDOUT_WEEKS, "stability": stability, "lines": lines}
    # write to a temporary file, then swap it in, so the app never loads a half-written file
    tmp = DATA_DIR / f"model_results.pkl.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(results, f)
    tmp.replace(DATA_DIR / "model_results.pkl")
    print(f"Done in {time.time() - t0:.0f}s. Saved {DATA_DIR / 'model_results.pkl'}")
    return results


def stability_test(seeds, value_per_account: float = 450) -> pd.DataFrame:
    """Refit the model on several simulated worlds and compare ROI with the truth."""
    rows = []
    for seed in seeds:
        df, truth = generate_data.build(seed)
        roi = fit_bank_mmm(df).roi_table(value_per_account)
        true_roi = truth["true_total_per_week"] * len(df) * value_per_account / 1000 / df[truth["channel"]].sum().to_numpy()
        for (_, r), t in zip(roi.iterrows(), true_roi):
            rows.append({"seed": seed, "channel": r["channel"], "estimated_ROI": r["ROI"], "true_ROI": t})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
