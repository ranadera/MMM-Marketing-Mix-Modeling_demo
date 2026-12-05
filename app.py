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

pages = [
    st.Page("views/executive_story.py", title="Executive story", icon="📊", default=True),
    st.Page("views/beginners_guide.py", title="Beginner's guide to MMM", icon="🎓"),
]
st.navigation(pages).run()
