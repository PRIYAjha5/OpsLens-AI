"""Small helper for reading Streamlit Community Cloud secrets safely."""


def get_streamlit_secret(name):
    """Return one configured Streamlit secret, or None if secrets are absent."""
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:
        # Streamlit raises when no secrets file/cloud secrets are configured.
        return None

    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
