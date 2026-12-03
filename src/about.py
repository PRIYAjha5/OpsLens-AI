"""About and help page for OpsLens AI."""

import streamlit as st

from src.ui import apply_global_styles


def render_about_page():
    """Explain the incident workflow and the educational model limits."""
    apply_global_styles()
    st.title("About OpsLens AI")
    st.markdown(
        '<p class="ops-subtitle">A guide to the incident workflow and its predictions.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("What OpsLens AI does")
    st.write(
        "OpsLens AI helps organize technical incident reports. It predicts an "
        "incident category and priority, can request an optional AI-generated "
        "root-cause hypothesis, and saves submitted incidents to local SQLite history."
    )

    st.subheader("How predictions work")
    category_column, priority_column = st.columns(2, gap="large")
    with category_column:
        with st.container(border=True):
            st.markdown("#### Category prediction")
            st.write(
                "The incident description is cleaned and converted into numerical "
                "TF-IDF text features. A trained V3 machine-learning classifier "
                "uses those features to predict Network, Database, Auth, or UI."
            )
    with priority_column:
        with st.container(border=True):
            st.markdown("#### Priority prediction")
            st.write(
                "A separate trained V3 classifier uses the same TF-IDF representation "
                "to predict P1, P2, P3, or P4. Category and priority are separate model outputs."
            )

    st.subheader("What TF-IDF means")
    st.write(
        "TF-IDF turns words into numbers. It gives more weight to words that help "
        "distinguish one incident description from another, so the trained models "
        "can work with text."
    )

    st.subheader("About model evaluation")
    st.info(
        "The current V1, V2, and V3 evaluation results use synthetic educational "
        "incident data. They are useful for demonstrating a machine-learning "
        "workflow, but do not establish accuracy on real company incidents."
    )
    st.caption(
        "Root-cause analysis is optional and AI-generated. Treat it as a possible "
        "explanation, not a confirmed diagnosis."
    )
