"""Database-backed dashboard for saved incident predictions."""

import html
import sqlite3

import pandas as pd
import streamlit as st

from src.database import get_all_incidents
from src.ui import PRIORITY_PALETTE, apply_global_styles


CATEGORY_ORDER = ["Network", "Database", "Auth", "UI"]
PRIORITY_ORDER = ["P1", "P2", "P3", "P4"]


def calculate_dashboard_data(incidents):
    """Calculate totals and chart values from saved incident rows only."""
    incidents_frame = pd.DataFrame(incidents)
    if incidents_frame.empty:
        incidents_frame = pd.DataFrame(
            columns=["description", "predicted_category", "predicted_priority", "created_at"]
        )

    category_counts = (
        incidents_frame["predicted_category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .rename("Incidents")
    )
    priority_counts = (
        incidents_frame["predicted_priority"]
        .value_counts()
        .reindex(PRIORITY_ORDER, fill_value=0)
        .rename("Incidents")
    )

    return {
        "total": len(incidents_frame),
        "p1": int((incidents_frame["predicted_priority"] == "P1").sum()),
        "p2": int((incidents_frame["predicted_priority"] == "P2").sum()),
        "category_counts": category_counts,
        "priority_counts": priority_counts,
        "incidents": incidents_frame,
    }


def build_recent_incidents_html(incidents, limit=5):
    """Build an escaped, compact table with shortened descriptions and priority badges."""
    rows = []
    for incident in incidents[:limit]:
        description = str(incident.get("description", ""))
        short_description = description if len(description) <= 180 else description[:177].rstrip() + "…"
        priority = str(incident.get("predicted_priority", ""))
        colors = PRIORITY_PALETTE.get(priority, PRIORITY_PALETTE["P4"])
        rows.append(
            "<tr>"
            '<td class="ops-recent-description" title="{}">{}</td>'
            "<td>{}</td>"
            '<td><span class="ops-priority-badge" style="background:{};color:{};border-color:{}">{}</span></td>'
            "<td>{}</td>"
            "</tr>".format(
                html.escape(description, quote=True),
                html.escape(short_description),
                html.escape(str(incident.get("predicted_category", ""))),
                colors["background"],
                colors["text"],
                colors["border"],
                html.escape(priority),
                html.escape(str(incident.get("created_at", ""))),
            )
        )

    return (
        '<div class="ops-recent-table-wrap"><table class="ops-recent-table">'
        "<thead><tr><th>Description</th><th>Category</th><th>Priority</th>"
        "<th>Submitted (UTC)</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _render_dashboard_styles():
    """Add dashboard-specific card and recent-table styling to the shared theme."""
    st.markdown(
        """
        <style>
        .ops-dashboard-header { margin-bottom: 1.2rem; }
        .ops-dashboard-header [data-testid="stButton"] button {
            min-height: 2.75rem;
            padding: 0.45rem 1rem;
            border-radius: 0.65rem;
            font-weight: 650;
        }
        .ops-recent-table-wrap {
            width: 100%;
            overflow-x: auto;
            border: 1px solid #E2E8F0;
            border-radius: 0.75rem;
            background: #FFFFFF;
        }
        .ops-recent-table { width: 100%; border-collapse: collapse; }
        .ops-recent-table th {
            background: #F8FAFC;
            color: #52637A;
            font-size: 0.8rem;
            font-weight: 650;
            text-align: left;
            white-space: nowrap;
        }
        .ops-recent-table td, .ops-recent-table th {
            padding: 0.8rem 0.9rem;
            border-bottom: 1px solid #E2E8F0;
            vertical-align: middle;
        }
        .ops-recent-table tbody tr:last-child td { border-bottom: 0; }
        .ops-recent-table tbody tr:hover { background: #F8FAFC; }
        .ops-recent-description { min-width: 18rem; max-width: 35rem; }
        @media (max-width: 768px) {
            .ops-recent-table td, .ops-recent-table th { padding: 0.65rem; }
            .ops-recent-description { min-width: 14rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard():
    """Render live metrics, charts, and the five newest incidents from SQLite."""
    apply_global_styles()
    _render_dashboard_styles()

    title_col, action_col = st.columns([5, 1.45], vertical_alignment="center")
    with title_col:
        st.title("Incident Overview")
        st.markdown(
            '<p class="ops-subtitle">Monitor incident volume, severity, and recent activity.</p>',
            unsafe_allow_html=True,
        )
    with action_col:
        st.button(
            "Submit Incident",
            type="primary",
            use_container_width=True,
            on_click=lambda: st.session_state.update(page_navigation="Submit Incident"),
        )

    try:
        incidents = get_all_incidents()
    except (sqlite3.Error, OSError):
        st.error("Incident data could not be loaded from the local database.")
        return

    dashboard = calculate_dashboard_data(incidents)

    total_card, p1_card, p2_card = st.columns(3, gap="large")
    total_card.metric("Total Incidents", dashboard["total"])
    p1_card.metric("P1 Critical Incidents", dashboard["p1"])
    p2_card.metric("P2 High Priority Incidents", dashboard["p2"])

    if dashboard["incidents"].empty:
        st.divider()
        st.subheader("Recent Incidents")
        st.info(
            "No incidents have been submitted yet. Your incident activity and charts will appear here after the first submission."
        )
        return

    st.divider()
    category_col, priority_col = st.columns(2, gap="large")
    with category_col:
        st.subheader("Incidents by Category")
        st.bar_chart(
            dashboard["category_counts"],
            color="#2563EB",
            horizontal=True,
            x_label="Number of incidents",
            y_label="Category",
        )
    with priority_col:
        st.subheader("Incidents by Priority")
        st.bar_chart(
            dashboard["priority_counts"],
            color="#2563EB",
            horizontal=True,
            x_label="Number of incidents",
            y_label="Priority",
        )

    st.divider()
    st.subheader("Recent Incidents")
    st.markdown(
        build_recent_incidents_html(incidents),
        unsafe_allow_html=True,
    )
