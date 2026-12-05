"""
ui_common.py
============
Small helpers shared by both pages of the Streamlit app
(views/executive_story.py and views/beginners_guide.py):
colours, chart styling and loading the saved model results.
"""

import pickle
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from mmm_model import CHANNEL_LABELS, CHANNELS

ROOT = Path(__file__).resolve().parent.parent
BANK = "Maplecrest National Bank"

# One fixed colour per channel, used in every chart (never changes between charts)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = {CHANNEL_LABELS[ch]: PALETTE[i] for i, ch in enumerate(CHANNELS)}
BASE_GREY, GREY, INK = "#d4d4d4", "#8f8f8f", "#191919"
SHORT_C, LONG_C = "#8dbbef", "#1b4f8f"   # short-term (light blue) vs long-term brand (dark blue)
LABELS = [CHANNEL_LABELS[c] for c in CHANNELS]


def style(fig: go.Figure, height: int = 380, hover: str = "x unified") -> go.Figure:
    """Same clean look for every chart."""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.18, title=None), hovermode=hover,
                      font=dict(color=INK, size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def show(fig: go.Figure, height: int = 380, hover: str = "x unified") -> None:
    st.plotly_chart(style(fig, height, hover), width="stretch")


def half_life(decay: float) -> float:
    """Weeks until an ad's effect has halved."""
    return float(np.log(0.5) / np.log(decay)) if decay > 0 else 0.0


@st.cache_resource(show_spinner="Fitting the models for the first time (about 30 seconds)...")
def load_results() -> dict:
    """Saved results from src/run_pipeline.py (re-created if the file is missing)."""
    path = ROOT / "data" / "model_results.pkl"
    if not path.exists():
        import run_pipeline
        return run_pipeline.run()
    with open(path, "rb") as f:
        return pickle.load(f)


def takeaway(text: str) -> None:
    """A highlighted 'key takeaway' box at the top of a chapter."""
    st.markdown(
        f"<div style='border-left:5px solid {LONG_C};background:#f3f7fc;padding:14px 18px;"
        f"border-radius:6px;margin:4px 0 18px 0;font-size:1.08rem;color:{INK}'>"
        f"<b>Key takeaway.</b> {text}</div>", unsafe_allow_html=True)
