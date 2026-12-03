"""Shared Streamlit views for submitting incidents and viewing history."""

import html
import re
import sqlite3

import streamlit as st

from src.database import get_all_incidents, save_incident
from src.prediction import (
    ModelArtifactError,
    load_v3_models,
    predict_incident,
    validate_description,
)
from src.root_cause import MissingGroqAPIKeyError, RootCauseError, generate_root_cause
from src.ui import (
    PRIORITY_PALETTE,
    apply_global_styles,
    render_priority_badge,
    render_priority_legend,
)


@st.cache_resource
def get_v3_models():
    """Load the saved V3 models once and reuse them across app reruns."""
    return load_v3_models()


ROOT_CAUSE_SECTION_LABELS = {
    "possible root cause": "Possible root cause",
    "technical explanation": "Technical explanation",
    "recommended troubleshooting steps": "Recommended troubleshooting steps",
    "suggested solution": "Suggested solution",
}


def split_root_cause_sections(analysis):
    """Split the LLM response into its requested labeled sections when present."""
    sections = {}
    current_section = None

    for line in analysis.splitlines():
        cleaned_line = re.sub(r"^\s*(?:#{1,6}\s*|\d+[.)]\s*|[-*]\s*)", "", line)
        cleaned_line = cleaned_line.strip().strip("*_").strip()
        matched_label = None
        inline_text = ""
        for label in ROOT_CAUSE_SECTION_LABELS:
            match = re.match(
                r"^{}[*_]*(?:\s*:\s*[*_]*\s*|\s+)(.*)$|^{}[*_]*$".format(
                    re.escape(label), re.escape(label)
                ),
                cleaned_line,
                flags=re.IGNORECASE,
            )
            if match:
                matched_label = label
                inline_text = (match.group(1) or "").strip()
                break

        if matched_label:
            current_section = ROOT_CAUSE_SECTION_LABELS[matched_label]
            sections.setdefault(current_section, [])
            if inline_text:
                sections[current_section].append(inline_text)
        elif current_section and line.strip():
            sections[current_section].append(line.strip())

    return {
        title: "\n".join(section_lines).strip()
        for title, section_lines in sections.items()
        if section_lines
    }


def filter_history_incidents(incidents, category="All", priority="All"):
    """Apply category and priority filters together to actual saved incidents."""
    return [
        incident
        for incident in incidents
        if (category == "All" or incident.get("predicted_category") == category)
        and (priority == "All" or incident.get("predicted_priority") == priority)
    ]


def build_history_table_html(incidents):
    """Build a readable, escaped table with expandable full descriptions."""
    rows = []
    for incident in incidents:
        description = str(incident.get("description", ""))
        preview = description if len(description) <= 160 else description[:157].rstrip() + "…"
        priority = str(incident.get("predicted_priority", ""))
        colors = PRIORITY_PALETTE.get(priority, PRIORITY_PALETTE["P4"])
        rows.append(
            "<tr>"
            '<td class="ops-history-id">#{}</td>'
            '<td class="ops-history-description"><span>{}</span>'
            '<details><summary>Read full description</summary><div>{}</div></details></td>'
            "<td>{}</td>"
            '<td><span class="ops-priority-badge" style="background:{};color:{};border-color:{}">{}</span></td>'
            '<td class="ops-history-time">{}</td>'
            "</tr>".format(
                html.escape(str(incident.get("id", ""))),
                html.escape(preview),
                html.escape(description),
                html.escape(str(incident.get("predicted_category", ""))),
                colors["background"],
                colors["text"],
                colors["border"],
                html.escape(priority),
                html.escape(str(incident.get("created_at", ""))),
            )
        )

    return (
        '<div class="ops-history-table-wrap"><table class="ops-history-table">'
        "<thead><tr><th>Incident ID</th><th>Description</th><th>Category</th>"
        "<th>Priority</th><th>Submitted (UTC)</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def render_submit_incident():
    """Render the incident form, predictions, persistence, and root cause."""
    apply_global_styles()
    st.title("Submit an Incident")
    st.markdown(
        '<p class="ops-subtitle">Share the symptoms and impact to receive an incident category and priority prediction.</p>',
        unsafe_allow_html=True,
    )

    with st.form("incident_submission_form"):
        description = st.text_area(
            "Incident description",
            placeholder=(
                "Describe what is failing, who or what is affected, when it started, "
                "and any error message. For example: The office VPN disconnects "
                "every few minutes, preventing staff from reaching internal tools."
            ),
            height=140,
            help="Include symptoms and impact. Do not include passwords, API keys, or other secrets.",
        )
        submitted = st.form_submit_button("Predict and Save Incident", type="primary")

    if not submitted:
        return

    validation_error = validate_description(description)
    if validation_error:
        st.error(validation_error)
        return

    try:
        # The spinner covers cached model loading (first run) and prediction.
        with st.spinner("Generating predictions..."):
            models = get_v3_models()
            category, priority = predict_incident(
                description,
                models["category_model"],
                models["priority_model"],
                models["vectorizer"],
            )
    except FileNotFoundError:
        st.error(
            "A required V3 model file is missing. Please verify that all model "
            "artifacts are present in the models folder."
        )
        return
    except ModelArtifactError as error:
        st.error(str(error))
        return
    except Exception:
        st.error(
            "The prediction could not be completed. Please verify the saved "
            "V3 models and try again."
        )
        return

    st.subheader("Prediction Results")
    category_card, priority_card = st.columns(2, gap="large")
    with category_card.container(border=True):
        st.metric("Predicted Category", category)
        st.caption("Predicted by the trained V3 category model.")
    with priority_card:
        with st.container(border=True):
            st.metric("Predicted Priority", priority)
            render_priority_badge(priority)
            st.caption("Predicted by the trained V3 priority model.")

    # Saving happens before the optional LLM call, so Groq outages cannot lose it.
    try:
        incident_id = save_incident(description, category, priority)
    except (sqlite3.Error, OSError):
        st.error(
            "Prediction succeeded, but the incident could not be saved to history. "
            "Please check local database availability and try again."
        )
    else:
        st.success("Incident saved successfully to SQLite history (ID {}).".format(incident_id))

    st.divider()
    st.subheader("Root Cause Analysis")
    st.caption("Optional AI-generated guidance based on the incident description and model predictions.")
    st.warning("The suggested root cause is a possible explanation, not a confirmed diagnosis.")
    try:
        with st.spinner("Generating root-cause analysis..."):
            analysis = generate_root_cause(description, category, priority)
    except MissingGroqAPIKeyError as error:
        st.info(str(error))
    except RootCauseError as error:
        st.warning(str(error))
    else:
        sections = split_root_cause_sections(analysis)
        if len(sections) >= 2:
            with st.container(border=True):
                for heading, content in sections.items():
                    st.markdown("#### {}".format(heading))
                    st.markdown(content)
        else:
            with st.container(border=True):
                st.markdown(analysis)


def render_incident_history():
    """Render saved incidents newest-first or a friendly empty-state message."""
    apply_global_styles()
    st.title("Incident History")
    st.markdown(
        '<p class="ops-subtitle">Review submitted incidents and the category and priority predicted by OpsLens AI.</p>',
        unsafe_allow_html=True,
    )

    try:
        incidents = get_all_incidents()
    except (sqlite3.Error, OSError):
        st.error("Could not load incident history from the local database.")
        return

    if not incidents:
        st.info("No incidents have been submitted yet. Submit an incident to see it here.")
        return

    categories = sorted(
        {
            incident.get("predicted_category")
            for incident in incidents
            if incident.get("predicted_category")
        }
    )
    priorities = sorted(
        {
            incident.get("predicted_priority")
            for incident in incidents
            if incident.get("predicted_priority")
        }
    )
    category_col, priority_col, count_col = st.columns([1, 1, 2], gap="large")
    with category_col:
        selected_category = st.selectbox("Category", ["All"] + categories)
    with priority_col:
        selected_priority = st.selectbox("Priority", ["All"] + priorities)

    filtered_incidents = filter_history_incidents(
        incidents, selected_category, selected_priority
    )
    render_priority_legend()
    count_col.caption(
        "Showing {} of {} incidents".format(len(filtered_incidents), len(incidents))
    )

    if not filtered_incidents:
        st.info("No incidents match these filters. Try a different category or priority.")
        return

    st.markdown(
        """
        <style>
        .ops-history-table-wrap {
            width: 100%; overflow-x: auto; border: 1px solid #E2E8F0;
            border-radius: 0.75rem; background: #FFFFFF;
        }
        .ops-history-table { width: 100%; border-collapse: collapse; }
        .ops-history-table th {
            background: #F8FAFC; color: #52637A; text-align: left;
            font-size: 0.8rem; font-weight: 650; white-space: nowrap;
        }
        .ops-history-table td, .ops-history-table th {
            padding: 0.8rem 0.9rem; border-bottom: 1px solid #E2E8F0;
            vertical-align: top;
        }
        .ops-history-table tbody tr:last-child td { border-bottom: 0; }
        .ops-history-table tbody tr:hover { background: #F8FAFC; }
        .ops-history-id { color: #64748B; white-space: nowrap; }
        .ops-history-description { min-width: 18rem; max-width: 36rem; }
        .ops-history-description details { margin-top: 0.35rem; }
        .ops-history-description summary { color: #2563EB; cursor: pointer; font-size: 0.85rem; }
        .ops-history-description details div { margin-top: 0.45rem; white-space: pre-wrap; }
        .ops-history-time { min-width: 10rem; white-space: nowrap; color: #52637A; }
        @media (max-width: 768px) {
            .ops-history-table td, .ops-history-table th { padding: 0.65rem; }
            .ops-history-description { min-width: 14rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        build_history_table_html(filtered_incidents),
        unsafe_allow_html=True,
    )
