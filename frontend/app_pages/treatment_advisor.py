"""CropHealth AI — Interactive Treatment & IPM Advisor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

import config
from frontend.components import api_client
from frontend.components.ui_helpers import (
    build_care_sheet_markdown,
    navigate_with_diagnosis,
    render_category_badge,
)
from ml.model_utils import parse_class_name

st.title("Treatment advisor", icon=":material/medication:")
st.caption(
    "Search all 22 crop conditions, track interactive field-action checklists, compare "
    "similar conditions side by side, and download printable care sheets."
)

backend_ok = api_client.backend_status_banner()
if not backend_ok:
    st.stop()

conditions_ok, conditions = api_client.list_advisory_conditions_cached()
if not conditions_ok:
    st.error("Could not load the advisory catalog from the backend.")
    st.stop()

enriched_conditions = []
for c in conditions:
    meta = parse_class_name(f"{c['crop']}_{c['condition']}")
    enriched_conditions.append(
        {
            "crop": c["crop"],
            "condition": c["condition"],
            "category": meta["category"],
            "label": f"{c['crop']} — {c['condition']}",
        }
    )

# Handle cross-page navigation prefill
incoming_crop = st.session_state.get("advisor_crop")
incoming_cond = st.session_state.get("advisor_condition")
if incoming_crop or incoming_cond:
    st.session_state["adv_search"] = ""
    st.session_state["adv_crop_pill"] = incoming_crop if incoming_crop in config.KNOWN_CROPS else "All"
    st.session_state["adv_cat_seg"] = "All"
    if incoming_crop and incoming_cond:
        target_label = f"{incoming_crop} — {incoming_cond}"
        match_lbl = next(
            (item["label"] for item in enriched_conditions if item["label"].lower() == target_label.lower()),
            None,
        )
        if match_lbl:
            st.session_state["adv_selected_label"] = match_lbl
    st.session_state["advisor_crop"] = None
    st.session_state["advisor_condition"] = None

st.session_state.setdefault("adv_search", "")
st.session_state.setdefault("adv_crop_pill", "All")
st.session_state.setdefault("adv_cat_seg", "All")


def _reset_filters() -> None:
    st.session_state["adv_search"] = ""
    st.session_state["adv_crop_pill"] = "All"
    st.session_state["adv_cat_seg"] = "All"


with st.container(border=True):
    f_col1, f_col2 = st.columns([1.4, 1], vertical_alignment="bottom")
    with f_col1:
        search_q = st.text_input(
            "Search condition or crop",
            placeholder="Type e.g. blight, armyworm, curl, mosaic, rust...",
            key="adv_search",
        )
    with f_col2:
        cat_filter = st.segmented_control(
            "Category",
            options=["All", "Disease", "Pest", "Healthy"],
            key="adv_cat_seg",
        )
        if cat_filter is None:
            cat_filter = "All"

    crop_filter = st.pills(
        "Filter by crop",
        options=["All", *sorted({item["crop"] for item in enriched_conditions})],
        key="adv_crop_pill",
    )
    if crop_filter is None:
        crop_filter = "All"

filtered = [
    item
    for item in enriched_conditions
    if (crop_filter == "All" or item["crop"] == crop_filter)
    and (cat_filter == "All" or item["category"].lower() == cat_filter.lower())
    and (not search_q.strip() or search_q.strip().lower() in item["label"].lower())
]

if not filtered:
    st.info("No conditions match your search or filters.")
    st.button("Reset filters", icon=":material/restart_alt:", on_click=_reset_filters)
    st.stop()

filtered_labels = [item["label"] for item in filtered]
if st.session_state.get("adv_selected_label") not in filtered_labels:
    st.session_state["adv_selected_label"] = filtered_labels[0]

sel_col, badge_col = st.columns([2.2, 1], vertical_alignment="bottom")
with sel_col:
    selected_label = st.selectbox(
        f"Select condition ({len(filtered_labels)} matching)",
        options=filtered_labels,
        key="adv_selected_label",
    )
selected_item = next(item for item in filtered if item["label"] == selected_label)
crop = selected_item["crop"]
condition = selected_item["condition"]

ok, adv = api_client.get_advisory_cached(crop, condition)
if not ok:
    st.error(adv)
    st.stop()
if not adv.get("found"):
    st.info(adv.get("message") or "No advisory entry found.")
    st.stop()

category = adv.get("category") or selected_item["category"]
with badge_col:
    with st.container(horizontal=True, horizontal_alignment="right"):
        render_category_badge(category)
        if st.button("Simulate risk", icon=":material/shield:", key="adv_to_risk"):
            navigate_with_diagnosis("risk", crop=crop, condition=condition, category=category, confidence=85.0)

st.markdown(f"## {crop} — {condition}")

tab_overview, tab_checklist, tab_treatment, tab_compare = st.tabs(
    [
        ":material/diagnosis: Symptoms & cause",
        ":material/checklist: Interactive action checklist",
        ":material/medical_information: Treatment & monitoring",
        ":material/compare_arrows: Compare two conditions",
    ]
)

with tab_overview:
    col_a, col_b = st.columns(2, gap="large")
    with col_a.container(border=True):
        st.subheader("Key symptoms", icon=":material/visibility:")
        for s in adv.get("symptoms", []):
            st.markdown(f"- {s}")
    with col_b.container(border=True):
        st.subheader("Likely cause", icon=":material/science:")
        st.write(adv.get("likely_cause", "N/A"))
        st.subheader("Prevention", icon=":material/health_and_safety:")
        for p in adv.get("prevention", []):
            st.markdown(f"- {p}")

with tab_checklist:
    checklist_store: dict[str, bool] = st.session_state.setdefault("action_checklist", {})
    all_steps = (
        [("Immediate", a) for a in adv.get("immediate_actions", [])]
        + [("IPM", a) for a in adv.get("ipm_actions", [])]
        + [("Prevention", p) for p in adv.get("prevention", [])]
    )
    cond_slug = f"{crop}_{condition}".lower().replace(" ", "_")

    done_count = 0
    for idx, (group, step_text) in enumerate(all_steps):
        key = f"chk_{cond_slug}_{idx}"
        if key not in st.session_state and key in checklist_store:
            st.session_state[key] = checklist_store[key]

    with st.container(border=True):
        st.caption("Check off field management actions as you apply or review them:")
        progress_slot = st.empty()
        for idx, (group, step_text) in enumerate(all_steps):
            key = f"chk_{cond_slug}_{idx}"
            checked = st.checkbox(f"**[{group}]** {step_text}", key=key)
            checklist_store[key] = checked
            if checked:
                done_count += 1

        total_steps = max(len(all_steps), 1)
        progress_slot.progress(
            done_count / total_steps,
            text=f"Field readiness: {done_count} of {len(all_steps)} recommended actions completed",
        )

        if done_count > 0:
            if st.button("Reset checklist", icon=":material/restart_alt:", key=f"reset_chk_{cond_slug}"):
                for idx in range(len(all_steps)):
                    key = f"chk_{cond_slug}_{idx}"
                    checklist_store[key] = False
                    st.session_state[key] = False
                st.rerun()

with tab_treatment:
    t_col1, t_col2 = st.columns(2, gap="large")
    with t_col1.container(border=True):
        st.subheader("General treatment guidance", icon=":material/medication:")
        st.write(adv.get("general_treatment", "N/A"))
        st.warning(
            "Always follow the product label and local agricultural extension guidance. "
            "This tool intentionally omits chemical dosage prescriptions.",
            icon=":material/warning:",
        )
    with t_col2.container(border=True):
        st.subheader("Monitoring schedule", icon=":material/event_repeat:")
        for m in adv.get("monitoring", []):
            st.markdown(f"- {m}")
        care_md = build_care_sheet_markdown(crop, condition, adv)
        filename = f"{crop.lower()}_{condition.lower().replace(' ', '_')}_care_sheet.md"
        st.download_button(
            "Download care sheet (.md)",
            data=care_md.encode("utf-8"),
            file_name=filename,
            mime="text/markdown",
            icon=":material/download:",
            type="primary",
            width="stretch",
        )

with tab_compare:
    all_labels = [item["label"] for item in enriched_conditions]
    other_options = [lbl for lbl in all_labels if lbl != selected_label] or all_labels
    compare_label = st.selectbox(
        "Choose a second condition to compare against",
        options=other_options,
        key="adv_compare_target",
    )
    cmp_item = next(item for item in enriched_conditions if item["label"] == compare_label)
    cmp_ok, cmp_adv = api_client.get_advisory_cached(cmp_item["crop"], cmp_item["condition"])

    c_left, c_right = st.columns(2, gap="large")
    for container, title_lbl, cat_val, data in (
        (c_left, selected_label, category, adv),
        (c_right, compare_label, cmp_item["category"], cmp_adv if cmp_ok and cmp_adv.get("found") else None),
    ):
        with container.container(border=True):
            st.markdown(f"#### {title_lbl}")
            render_category_badge(cat_val)
            if data:
                st.markdown("**Symptoms**")
                for s in data.get("symptoms", []):
                    st.markdown(f"- {s}")
                st.markdown("**Likely cause**")
                st.write(data.get("likely_cause", "N/A"))
                st.markdown("**Treatment**")
                st.write(data.get("general_treatment", "N/A"))
            else:
                st.info("Advisory unavailable.")

with st.expander("Browse full catalog (22 conditions)", icon=":material/list_alt:"):
    st.dataframe(
        pd.DataFrame(enriched_conditions)[["crop", "condition", "category"]],
        hide_index=True,
        column_config={
            "crop": st.column_config.TextColumn("Crop"),
            "condition": st.column_config.TextColumn("Condition"),
            "category": st.column_config.TextColumn("Category"),
        },
    )
