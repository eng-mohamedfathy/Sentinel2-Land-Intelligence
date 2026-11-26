import streamlit as st

from services.project import WEBSITE
from views import about, analytics, classification

st.set_page_config(page_title="Sentinel-2 Land Intelligence Platform", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(WEBSITE / "assets/theme.css")
st.html('<div class="brand"><span class="brand-index" aria-hidden="true">S2</span>'
        '<span>Sentinel-2 Land Intelligence Platform</span></div>')

pages = {"Classification": classification.render, "Analytics Dashboard": analytics.render, "About": about.render}
page = st.segmented_control("Primary navigation", list(pages), default="Classification",
                            key="primary_page", label_visibility="collapsed")
pages[page or "Classification"]()
