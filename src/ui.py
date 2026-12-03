"""Shared visual helpers for OpsLens AI Streamlit pages."""

import html


PRIORITY_PALETTE = {
    "P1": {"background": "#FEE2E2", "text": "#991B1B", "border": "#FCA5A5"},
    "P2": {"background": "#FEF3C7", "text": "#92400E", "border": "#FCD34D"},
    "P3": {"background": "#DBEAFE", "text": "#1E40AF", "border": "#93C5FD"},
    "P4": {"background": "#E5E7EB", "text": "#374151", "border": "#D1D5DB"},
}


def apply_global_styles():
    """Apply consistent typography, spacing, navigation, and surface styles."""
    import streamlit as st

    st.markdown(
        """
        <style>
        :root {
            --ops-navy: #172B4D;
            --ops-blue: #2563EB;
            --ops-muted: #64748B;
            --ops-line: #E2E8F0;
            --ops-canvas: #F5F7FB;
            --ops-surface: #FFFFFF;
        }
        [data-testid="stAppViewContainer"] { background: var(--ops-canvas); }
        [data-testid="stMainBlockContainer"] {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }
        h1, h2, h3, h4 {
            color: var(--ops-navy);
            letter-spacing: -0.02em;
            font-weight: 700;
        }
        h1 { font-size: 2rem; }
        h2 { font-size: 1.5rem; }
        h3 { font-size: 1.15rem; }
        p, li { line-height: 1.55; }
        hr { border-color: var(--ops-line); }
        [data-testid="stSidebar"] {
            background: var(--ops-surface);
            border-right: 1px solid var(--ops-line);
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.8rem; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
            margin-bottom: 0;
        }
        [data-testid="stSidebar"] [role="radiogroup"] { gap: 0.3rem; }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 0.65rem;
            padding: 0.48rem 0.65rem;
            transition: background-color 120ms ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #F1F5F9;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #EAF1FF;
            border-left: 3px solid var(--ops-blue);
            color: var(--ops-navy);
            font-weight: 650;
        }
        [data-testid="stMetric"] {
            background: var(--ops-surface);
            border: 1px solid var(--ops-line);
            border-radius: 0.85rem;
            padding: 1rem 1.15rem;
            box-shadow: 0 3px 12px rgba(23, 43, 77, 0.05);
        }
        [data-testid="stMetricLabel"] { color: #52637A; }
        [data-testid="stMetricValue"] { color: var(--ops-navy); }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--ops-line);
            border-radius: 0.75rem;
            overflow: hidden;
        }
        [data-testid="stForm"] {
            background: var(--ops-surface);
            border: 1px solid var(--ops-line);
            border-radius: 0.85rem;
            padding: 1.1rem;
        }
        [data-testid="stFormSubmitButton"] button[kind="primary"] {
            border-radius: 0.6rem;
            font-weight: 650;
        }
        .ops-brand {
            color: var(--ops-navy);
            font-size: 1.15rem;
            font-weight: 750;
            line-height: 1.25;
        }
        .ops-brand-caption {
            color: var(--ops-muted);
            font-size: 0.82rem;
            margin-top: 0.2rem;
        }
        .ops-subtitle { color: var(--ops-muted); font-size: 1rem; }
        .ops-priority-badge {
            display: inline-block;
            border: 1px solid;
            border-radius: 999px;
            padding: 0.22rem 0.62rem;
            font-size: 0.82rem;
            font-weight: 700;
            line-height: 1.25;
        }
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding-top: 1.2rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
            h1 { font-size: 1.65rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_priority_badge(priority):
    """Render a small colored priority label beneath the prediction metric."""
    import streamlit as st

    colors = PRIORITY_PALETTE.get(str(priority), PRIORITY_PALETTE["P4"])
    label = html.escape(str(priority))
    st.markdown(
        '<span class="ops-priority-badge" style="background:{};color:{};border-color:{}">{}</span>'.format(
            colors["background"], colors["text"], colors["border"], label
        ),
        unsafe_allow_html=True,
    )


def render_priority_legend():
    """Show the priority color key without changing table contents."""
    import streamlit as st

    chips = []
    for priority, colors in PRIORITY_PALETTE.items():
        chips.append(
            '<span class="ops-priority-badge" style="background:{};color:{};border-color:{}">{}</span>'.format(
                colors["background"],
                colors["text"],
                colors["border"],
                html.escape(priority),
            )
        )
    st.markdown(
        '<div style="display:flex;gap:.45rem;flex-wrap:wrap;align-items:center">'
        + "".join(chips)
        + "</div>",
        unsafe_allow_html=True,
    )
