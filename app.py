import sqlite3

import streamlit as st

from src.about import render_about_page
from src.dashboard import render_dashboard
from src.evaluation_dashboard import render_evaluation_dashboard
from src.database import initialize_database
from src.incident_views import render_incident_history, render_submit_incident

st.set_page_config(page_title="OpsLens AI", page_icon="O", layout="wide")

# Ensure the local database and table exist when the app starts.
try:
    initialize_database()
    database_initialization_error = None
except (sqlite3.Error, OSError):
    database_initialization_error = str(error)

st.sidebar.markdown(
    '<div class="ops-brand">OpsLens AI</div>'
    '<div class="ops-brand-caption">Intelligent incident management</div>',
    unsafe_allow_html=True,
)

if database_initialization_error:
    st.sidebar.warning(
        "Incident storage is unavailable. Saving and history may not work."
    )

navigation = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Submit Incident",
        "Incident History",
        "Model Evaluation",
        "About / Help",
    ],
    key="page_navigation",
)

if navigation == "Dashboard":
    render_dashboard()
elif navigation == "Submit Incident":
    render_submit_incident()
elif navigation == "Incident History":
    render_incident_history()
elif navigation == "Model Evaluation":
    render_evaluation_dashboard()
elif navigation == "About / Help":
    render_about_page()
