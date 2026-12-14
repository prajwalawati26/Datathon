"""Shared UI HTML rendering and logging helpers."""

from __future__ import annotations

import logging
import streamlit as st


def get_logger(name: str = "agroguide") -> logging.Logger:
    """Return a configured module logger without duplicating handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def render_clean_html(raw_html: str) -> None:
    """Strip indentation and blank lines before rendering HTML so Markdown never treats it as a code block."""
    compact = " ".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)
