"""CropHealth AI — Streamlit entrypoint and multipage router."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from frontend.components import api_client
from frontend.components.field_design import install_theme
from frontend.components.ui_helpers import (
    PAGE_PATHS,
    init_shared_state,
    navigate_with_diagnosis,
    render_category_badge,
)

st.set_page_config(
    page_title="CropHealth AI",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="auto",
)

init_shared_state()
install_theme()


@st.dialog("Open on another phone or tablet")
def _show_mobile_share_dialog() -> None:
    app_url = ""
    try:
        app_url = st.context.url or ""
    except Exception:  # noqa: BLE001
        app_url = ""

    st.markdown(
        "Share your live **CropHealth AI** session with a teacher or fellow farmer on another device."
    )
    if app_url:
        st.text_input("Current app URL", value=app_url, disabled=True, key="share_url_box")
    st.markdown(
        """
**Quick options:**
1. **Cloud deployment (Streamlit Cloud):** Open your public `*.streamlit.app` link directly on any phone browser.
2. **Local laptop demo (same Wi-Fi / hotspot):** Run Streamlit with `--server.address 0.0.0.0` and open `http://<your-laptop-ip>:8501`.
3. **Instant public tunnel:** Run `ngrok http 8501` and open the generated `https://...ngrok-free.app` link on any mobile data connection.

Once opened on mobile, tap **Live camera** inside **Disease detection** or **Pest detection** to snap a leaf photo directly!
"""
    )


pages = [
    st.Page(PAGE_PATHS["home"], title="Home", icon=":material/home:", default=True),
    st.Page(PAGE_PATHS["disease"], title="Disease detection", icon=":material/biotech:", url_path="Disease_Detection"),
    st.Page(PAGE_PATHS["pest"], title="Pest detection", icon=":material/pest_control:", url_path="Pest_Detection"),
    st.Page(PAGE_PATHS["risk"], title="Risk simulator", icon=":material/shield:", url_path="Risk_Assessment"),
    st.Page(PAGE_PATHS["advisor"], title="Treatment advisor", icon=":material/medication:", url_path="Treatment_Advisor"),
    st.Page(PAGE_PATHS["history"], title="History & analytics", icon=":material/analytics:", url_path="History_Analytics"),
]

current_page = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown("### :material/eco: CropHealth AI")
    st.caption("Cashew · Cassava · Maize · Tomato")

    health = st.session_state.get("crop_health_status")
    with st.container(border=True):
        if health is not None:
            st.badge("API connected", icon=":material/cloud_done:", color="green")
            if health.get("demo_mode"):
                st.badge("Demo mode", icon=":material/science:", color="blue")
            elif health.get("model_loaded"):
                st.badge(
                    f"EfficientNetB0 · {health.get('num_classes', 0)} classes",
                    icon=":material/memory:",
                    color="green",
                )
            else:
                st.badge("Model loads on first scan", icon=":material/hourglass_empty:", color="orange")
        elif "crop_health_status" in st.session_state:
            st.badge("Scan service not responding yet", icon=":material/cloud_off:", color="orange")
            st.caption("The free host may be waking up. Weather and the simulator still work.")
        else:
            st.caption("Status is checked only on request.")

        if st.button("Check scan service", icon=":material/refresh:", width="stretch"):
            with st.spinner("Checking the scan service…"):
                st.session_state["crop_health_status"] = api_client.check_health()
            st.rerun()

    active_diag = st.session_state.get("active_diagnosis")
    if active_diag:
        with st.container(border=True):
            st.caption("Active scan context")
            st.markdown(f"**{active_diag['label']}**")
            render_category_badge(active_diag["category"])
            st.caption(f"Confidence: {active_diag['confidence']:.1f}%")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Risk", icon=":material/shield:", width="stretch", key="sb_go_risk"):
                    navigate_with_diagnosis(
                        "risk",
                        crop=active_diag["crop"],
                        condition=active_diag["condition"],
                        category=active_diag["category"],
                        confidence=active_diag["confidence"],
                    )
            with col_b:
                if st.button("Care", icon=":material/medication:", width="stretch", key="sb_go_adv"):
                    navigate_with_diagnosis(
                        "advisor",
                        crop=active_diag["crop"],
                        condition=active_diag["condition"],
                    )
            if st.button("Clear scan", icon=":material/close:", width="stretch", key="sb_clear_diag"):
                st.session_state["active_diagnosis"] = None
                st.rerun()

    if st.button("Demo on mobile phone", icon=":material/qr_code_2:", width="stretch"):
        _show_mobile_share_dialog()

current_page.run()
