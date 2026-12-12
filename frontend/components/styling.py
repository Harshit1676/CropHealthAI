"""Legacy styling shim — delegates to native Streamlit elements and theme config."""
from __future__ import annotations

import streamlit as st

from frontend.components.ui_helpers import render_category_badge, render_risk_badge


def inject_css() -> None:
    """No-op: styling is handled natively via .streamlit/config.toml."""


def page_header(title: str, subtitle: str, *, icon: str | None = None) -> None:
    if icon:
        st.title(title, icon=icon)
    else:
        st.title(title)
    st.caption(subtitle)


def risk_badge_html(level: str) -> str:
    render_risk_badge(level)
    return ""


def category_badge_html(category: str) -> str:
    render_category_badge(category)
    return ""


def card_start() -> None:
    """No-op kept for backward import safety; prefer `with st.container(border=True):`."""


def card_end() -> None:
    """No-op kept for backward import safety."""
