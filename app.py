"""
app.py - entry point of the Streamlit app for the Maplecrest National Bank MMM demo.

Run with:   streamlit run app.py

The app has two separate pages (switch between them at the top of the sidebar):
  * Executive story          views/executive_story.py   (the results, told for decision-makers)
  * Beginner's guide to MMM  views/beginners_guide.py   (the concepts, explained in simple terms)
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # so pages can import our modules

st.set_page_config(page_title="Maplecrest National Bank | Marketing Mix Modeling", page_icon="🏦", layout="wide")

# Streamlit forgets the value of a widget that is not drawn on the current page. Re-saving
# these keys on every run keeps the user's choices (chapter, sliders, quiz answers...)
# when they switch between the two pages and back.
PERSISTENT_PREFIXES = ("chapter", "level", "value_per_account", "tv_score", "s_", "exact_plan", "quiz_", "bg_", "realloc_", "price_")
for key in list(st.session_state.keys()):
    if key.startswith(PERSISTENT_PREFIXES):
        st.session_state[key] = st.session_state[key]

# A light layer of styling on top of the theme in .streamlit/config.toml
st.markdown("""
<style>
h1 { color: #3a1f0d; }
[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #f3d9c6; border-left: 5px solid #e8661f;
    border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(120, 60, 20, 0.10);
}
[data-testid="stMetricValue"] { color: #3a1f0d; }
.st-key-toolbar {
    background: linear-gradient(90deg, #9a3412 0%, #ea6a1f 100%); border-radius: 12px; padding: 10px 14px 4px 14px;
}
.st-key-toolbar p, .st-key-toolbar label { color: #ffffff !important; }
.st-key-toolbar button { background: rgba(255, 255, 255, 0.10); color: #ffffff; border-color: rgba(255, 255, 255, 0.35); }
.st-key-toolbar button[aria-checked="true"] { background: #ffffff !important; border-color: #ffffff !important; }
.st-key-toolbar button[aria-checked="true"] p { color: #9a3412 !important; font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { background: #fff4ec; border-radius: 8px 8px 0 0; padding: 6px 12px; }
.stTabs [aria-selected="true"] { background: #d9531e; }
.stTabs [aria-selected="true"] p { color: #ffffff; }
</style>
""", unsafe_allow_html=True)

pages = [
    st.Page("views/executive_story.py", title="Executive story", icon="📊", default=True),
    st.Page("views/beginners_guide.py", title="Beginner's guide to MMM", icon="🎓"),
]
st.navigation(pages).run()
