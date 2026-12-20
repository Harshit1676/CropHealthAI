"""Shared interactive diagnostic workbench for Disease Detection and Pest Detection."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from frontend.components import api_client
from frontend.components.loupe_component import render_leaf_loupe
from frontend.components.ui_helpers import (
    analyze_image_telemetry,
    apply_image_transforms,
    get_sample_catalog,
    has_local_test_images,
    image_to_jpeg_bytes,
    navigate_with_diagnosis,
    render_category_badge,
    render_risk_badge,
    render_status_badge,
)


def _run_diagnostic_pipeline(
    image_bytes: bytes,
    filename: str,
    mode: str,
    image_sig: str,
) -> dict[str, Any] | None:
    """Call /predict, /risk, and /advisory with a live st.status indicator."""
    with st.status("Analyzing leaf specimen...", expanded=True) as status_box:
        st.write("Preparing specimen and contacting inference API...")
        ok, result = api_client.predict_image(image_bytes, filename, "image/jpeg")
        if not ok:
            status_box.update(label="Analysis failed", state="error", expanded=True)
            st.error(result)
            return None

        if not result.get("success"):
            status_box.update(label="Model not ready", state="error", expanded=True)
            st.warning(result.get("message") or "Model not trained yet.")
            return None

        st.write(f"Detected **{result['label']}** ({result['confidence']:.1f}% confidence)")

        risk_payload = {
            "crop": result["crop"],
            "condition": result["condition"],
            "category": result["category"],
            "confidence": result["confidence"],
            "crop_stage": "Vegetative",
            "historical_risk": "Medium",
        }
        risk_ok, risk_data = api_client.calculate_risk(risk_payload)

        st.write("Loading treatment advisory & risk factors...")
        adv_ok, adv_data = api_client.get_advisory_cached(result["crop"], result["condition"])

        bundle = {
            "prediction": result,
            "risk": risk_data if risk_ok else None,
            "risk_error": None if risk_ok else risk_data,
            "advisory": adv_data if (adv_ok and adv_data.get("found")) else None,
            "sig": image_sig,
            "filename": filename,
        }

        auto_save_key = f"autosaved_{mode}_{image_sig}"
        if not st.session_state.get(auto_save_key):
            save_payload = {
                "crop": result["crop"],
                "prediction": result["condition"],
                "confidence": result["confidence"],
                "risk_score": risk_data.get("risk_score") if risk_ok else None,
                "risk_level": risk_data.get("risk_level") if risk_ok else None,
                "temperature": None,
                "humidity": None,
                "rainfall": None,
                "location": None,
            }
            saved_ok, _ = api_client.save_prediction(save_payload)
            if saved_ok:
                st.session_state[auto_save_key] = True

        st.session_state["active_diagnosis"] = {
            "crop": result["crop"],
            "condition": result["condition"],
            "category": result["category"],
            "confidence": result["confidence"],
            "label": result["label"],
            "status": result.get("status", "confident"),
            "risk_score": risk_data.get("risk_score") if risk_ok else None,
            "risk_level": risk_data.get("risk_level") if risk_ok else None,
        }

        status_box.update(
            label=f"Diagnosis complete: {result['label']}",
            state="complete",
            expanded=False,
        )
        st.toast(f"Analyzed {result['label']} ({result['confidence']:.1f}%)", icon=":material/check_circle:")
        return bundle


def _render_top_predictions_chart(top_predictions: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(top_predictions)
    if df.empty:
        return

    df = df.sort_values("confidence", ascending=False).reset_index(drop=True)
    df["Category"] = df["category"].str.capitalize()
    df["ConfLabel"] = df["confidence"].map(lambda v: f"{v:.1f}%")
    order = df["label"].tolist()
    color_scale = alt.Scale(
        domain=["Disease", "Pest", "Healthy"],
        range=["#DC2626", "#D97706", "#16A34A"],
    )

    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
    )
    bars = base.mark_bar(cornerRadiusEnd=6, size=24).encode(
        x=alt.X("confidence:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 112])),
        color=alt.Color(
            "Category:N",
            scale=color_scale,
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Class"),
            alt.Tooltip("Category:N", title="Category"),
            alt.Tooltip("confidence:Q", title="Confidence (%)", format=".2f"),
        ],
    )
    labels = base.mark_text(align="left", dx=6, fontWeight="bold", color="#94A3B8").encode(
        x=alt.X("confidence:Q"),
        text=alt.Text("ConfLabel:N"),
    )
    chart_height = max(210, len(df) * 44 + 85)
    chart = alt.layer(bars, labels).properties(height=chart_height)
    st.altair_chart(chart, height=chart_height)


def _render_confusion_comparator(top_predictions: list[dict[str, Any]]) -> None:
    if len(top_predictions) < 2:
        return
    first, second = top_predictions[0], top_predictions[1]
    _, adv1 = api_client.get_advisory_cached(first["crop"], first["condition"])
    _, adv2 = api_client.get_advisory_cached(second["crop"], second["condition"])

    col1, col2 = st.columns(2)
    for col, pred, adv, rank in (
        (col1, first, adv1, "Top-1 Candidate"),
        (col2, second, adv2, "Top-2 Candidate"),
    ):
        with col.container(border=True):
            st.caption(rank)
            st.markdown(f"**{pred['label']}** ({pred['confidence']:.1f}%)")
            render_category_badge(pred["category"])
            if isinstance(adv, dict) and adv.get("found"):
                st.markdown("**Key symptoms:**")
                for symptom in adv.get("symptoms", [])[:3]:
                    st.markdown(f"- {symptom}")
                st.caption(f"Cause: {adv.get('likely_cause', 'N/A')}")
            else:
                st.caption("No detailed symptom comparison available.")


def _select_sample_callback(mode: str, sample_id: str, sample_path: str) -> None:
    data_bytes = Path(sample_path).read_bytes()
    sig = hashlib.md5(data_bytes).hexdigest()[:12]
    st.session_state[f"{mode}_selected_sample_id"] = sample_id
    st.session_state[f"{mode}_raw_bytes"] = data_bytes
    st.session_state[f"{mode}_raw_name"] = Path(sample_path).name
    st.session_state[f"{mode}_source_sig"] = sig
    st.session_state[f"{mode}_rot"] = 0
    st.session_state[f"{mode}_bright"] = 1.0
    st.session_state[f"{mode}_contrast"] = 1.0


def _reset_adjustments_callback(mode: str) -> None:
    st.session_state[f"{mode}_rot"] = 0
    st.session_state[f"{mode}_bright"] = 1.0
    st.session_state[f"{mode}_contrast"] = 1.0


def render_detection_workbench(mode: str = "disease") -> None:
    """Render interactive Upload / Camera / Sample Leaf specimen diagnostic workbench."""
    is_pest = mode == "pest"
    page_title = "Pest detection" if is_pest else "Disease detection"
    page_icon = ":material/pest_control:" if is_pest else ":material/biotech:"
    subtitle = (
        "Detect leaf pests (Fall Armyworm, Grasshopper, Leaf Beetle, Leaf Miner, Green Mite) "
        "from an upload, phone camera snap, or built-in sample specimen."
        if is_pest
        else "Detect crop diseases and pests across Cashew, Cassava, Maize, and Tomato with "
        "live magnification, confidence diagnostics, risk estimation, and care plans."
    )

    st.title(page_title, icon=page_icon)
    st.caption(subtitle)

    st.caption("The first scan after a quiet period may take longer while the model service starts.")

    # Session keys scoped per mode
    raw_bytes_key = f"{mode}_raw_bytes"
    raw_name_key = f"{mode}_raw_name"
    source_sig_key = f"{mode}_source_sig"
    analyzed_source_sig_key = f"{mode}_analyzed_source_sig"
    bundle_key = f"{mode}_bundle"
    sample_id_key = f"{mode}_selected_sample_id"
    rot_key = f"{mode}_rot"
    bright_key = f"{mode}_bright"
    contrast_key = f"{mode}_contrast"

    for k, default in (
        (raw_bytes_key, None),
        (raw_name_key, None),
        (source_sig_key, None),
        (analyzed_source_sig_key, None),
        (bundle_key, None),
        (sample_id_key, None),
        (rot_key, 0),
        (bright_key, 1.0),
        (contrast_key, 1.0),
    ):
        st.session_state.setdefault(k, default)

    col_input, col_result = st.columns([1.05, 1.25], gap="large")

    with col_input:
        with st.container(border=True):
            st.subheader("1. Specimen input", icon=":material/add_a_photo:")

            source_options = {
                "upload": ":material/upload_file: Upload",
                "camera": ":material/photo_camera: Camera",
                "sample": ":material/photo_library: Sample gallery",
            }
            source_mode = st.segmented_control(
                "Input source",
                options=list(source_options.keys()),
                format_func=lambda k: source_options[k],
                default="sample" if st.session_state[raw_bytes_key] is None and is_pest else "upload",
                key=f"{mode}_source_mode",
                label_visibility="collapsed",
                width="stretch",
            )
            if source_mode is None:
                source_mode = "upload"

            if source_mode == "upload":
                uploaded = st.file_uploader(
                    "Upload a leaf photo (JPG, JPEG, PNG)",
                    type=["jpg", "jpeg", "png"],
                    key=f"{mode}_uploader",
                )
                if uploaded is not None:
                    data_bytes = uploaded.getvalue()
                    sig = hashlib.md5(data_bytes).hexdigest()[:12]
                    if sig != st.session_state[source_sig_key]:
                        st.session_state[raw_bytes_key] = data_bytes
                        st.session_state[raw_name_key] = uploaded.name
                        st.session_state[source_sig_key] = sig
                        st.session_state[rot_key] = 0
                        st.session_state[bright_key] = 1.0
                        st.session_state[contrast_key] = 1.0

            elif source_mode == "camera":
                st.caption("Tip: Point your phone camera steadily at the leaf lesion in good light.")
                captured = st.camera_input(
                    "Capture leaf image",
                    key=f"{mode}_camera",
                    resolution="720p",
                )
                if captured is not None:
                    data_bytes = captured.getvalue()
                    sig = hashlib.md5(data_bytes).hexdigest()[:12]
                    if sig != st.session_state[source_sig_key]:
                        st.session_state[raw_bytes_key] = data_bytes
                        st.session_state[raw_name_key] = "camera_leaf.jpg"
                        st.session_state[source_sig_key] = sig
                        st.session_state[rot_key] = 0
                        st.session_state[bright_key] = 1.0
                        st.session_state[contrast_key] = 1.0

            else:
                include_local = False
                if has_local_test_images():
                    include_local = st.toggle(
                        "Include all 22 local test classes",
                        value=False,
                        key=f"{mode}_include_local_samples",
                    )

                catalog = get_sample_catalog(include_local_test=include_local)
                if is_pest:
                    catalog = sorted(catalog, key=lambda s: (s["category"] != "pest", s["label"]))

                crop_filter = st.pills(
                    "Filter samples by crop",
                    options=["All", "Cashew", "Cassava", "Maize", "Tomato"],
                    default="All",
                    key=f"{mode}_sample_crop_filter",
                )
                filtered_samples = [
                    s for s in catalog if crop_filter in (None, "All") or s["crop"] == crop_filter
                ]
                if not filtered_samples:
                    st.info("No samples match that filter.")
                else:
                    with st.container(height=340, border=False):
                        cols = st.columns(2)
                        for idx, sample in enumerate(filtered_samples):
                            with cols[idx % 2].container(border=True):
                                st.image(sample["path"], width="stretch")
                                st.caption(f"**{sample['label']}**")
                                is_selected = st.session_state[sample_id_key] == sample["id"]
                                btn_label = "Selected" if is_selected else "Use leaf"
                                st.button(
                                    btn_label,
                                    key=f"{mode}_pick_{sample['id']}",
                                    type="primary" if is_selected else "secondary",
                                    width="stretch",
                                    on_click=_select_sample_callback,
                                    args=(mode, sample["id"], sample["path"]),
                                )

        processed_bytes: bytes | None = None
        processed_sig: str | None = None

        if st.session_state[raw_bytes_key] is not None:
            raw_img = Image.open(io.BytesIO(st.session_state[raw_bytes_key]))

            with st.container(border=True):
                header_row = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
                with header_row:
                    st.subheader("Specimen inspector", icon=":material/zoom_in:")
                    preview_style = st.segmented_control(
                        "Preview mode",
                        options=["Interactive loupe", "Standard view"],
                        default="Interactive loupe",
                        key=f"{mode}_preview_style",
                        label_visibility="collapsed",
                    )

                with st.expander("Adjust orientation & exposure", icon=":material/tune:"):
                    rot = st.segmented_control(
                        "Rotate",
                        options=[0, 90, 180, 270],
                        format_func=lambda deg: f"{deg}°",
                        key=rot_key,
                    )
                    if rot is None:
                        rot = 0
                    adj_col1, adj_col2 = st.columns(2)
                    with adj_col1:
                        bright = st.slider("Brightness", 0.6, 1.6, step=0.05, key=bright_key)
                    with adj_col2:
                        contrast = st.slider("Contrast", 0.6, 1.6, step=0.05, key=contrast_key)

                    st.button(
                        "Reset adjustments",
                        key=f"{mode}_reset_adj",
                        icon=":material/restart_alt:",
                        on_click=_reset_adjustments_callback,
                        args=(mode,),
                    )

                processed_img = apply_image_transforms(
                    raw_img,
                    rotation_deg=st.session_state[rot_key] or 0,
                    brightness=st.session_state[bright_key],
                    contrast=st.session_state[contrast_key],
                )
                processed_bytes = image_to_jpeg_bytes(processed_img)
                processed_sig = hashlib.md5(processed_bytes).hexdigest()[:12]
                telemetry = analyze_image_telemetry(processed_img)

                if preview_style == "Standard view":
                    st.image(processed_img, caption=st.session_state[raw_name_key], width="stretch")
                else:
                    render_leaf_loupe(processed_img, key=f"{mode}_loupe")

                quality_color = "green" if telemetry["quality"] == "Good" else "orange"
                st.markdown(
                    f":blue-badge[{telemetry['width']}×{telemetry['height']} px] "
                    f":{quality_color}-badge[Lighting & focus: {telemetry['quality']}] "
                    f":gray-badge[Sharpness {telemetry['sharpness']}]"
                )
                if telemetry["hints"]:
                    st.caption(" · ".join(telemetry["hints"]))

            ctrl_row = st.container(horizontal=True, vertical_alignment="center")
            with ctrl_row:
                auto_analyze = st.toggle(
                    "Auto-analyze on new image",
                    value=True,
                    key=f"{mode}_auto_analyze",
                )
            run_clicked = st.button(
                "Analyze for pests" if is_pest else "Analyze leaf image",
                type="primary",
                icon=":material/search:",
                width="stretch",
                key=f"{mode}_analyze_btn",
            )
        else:
            auto_analyze = True
            run_clicked = False

    with col_result:
        with st.container(border=True):
            st.subheader("2. Diagnostic result", icon=":material/insights:")

            should_auto_run = (
                processed_bytes is not None
                and auto_analyze
                and st.session_state[source_sig_key] != st.session_state[analyzed_source_sig_key]
            )

            if (run_clicked or should_auto_run) and processed_bytes is not None:
                bundle = _run_diagnostic_pipeline(
                    processed_bytes,
                    st.session_state[raw_name_key] or "specimen.jpg",
                    mode,
                    processed_sig or "scan",
                )
                if bundle is not None:
                    st.session_state[bundle_key] = bundle
                st.session_state[analyzed_source_sig_key] = st.session_state[source_sig_key]

            bundle = st.session_state.get(bundle_key)
            if bundle is None:
                st.info(
                    "Upload a leaf photo, snap one with your camera, or pick a specimen from the "
                    "**Sample gallery** to view AI classification, confidence scores, risk analysis, "
                    "and treatment guidance.",
                    icon=":material/touch_app:",
                )
            else:
                result = bundle["prediction"]
                risk_data = bundle.get("risk")

                if processed_sig and bundle.get("sig") != processed_sig:
                    st.caption("Specimen orientation/exposure changed — click **Analyze** to re-score with updated image.")

                if result.get("demo_mode"):
                    st.warning(result.get("message") or "Running in demo mode.", icon=":material/science:")

                st.markdown(f"### {result['label']}")
                with st.container(horizontal=True):
                    render_category_badge(result["category"])
                    render_status_badge(result.get("status", "confident"))

                status = result.get("status", "confident")
                confidence = float(result.get("confidence", 0.0))
                margin = float(result.get("margin", 0.0))

                if is_pest:
                    cat = result["category"]
                    if cat == "pest":
                        st.success(f"Pest infestation identified: **{result['condition']}**", icon=":material/pest_control:")
                    elif cat == "healthy":
                        st.success("No pest damage detected — foliage looks healthy.", icon=":material/eco:")
                    else:
                        st.info(
                            f"This specimen resembles a **plant disease** (**{result['label']}**) rather than a pest.",
                            icon=":material/biotech:",
                        )

                if status == "uncertain":
                    st.warning(
                        result.get("message")
                        or "Model confidence or top-2 margin is low. Try brighter lighting or tighter leaf framing.",
                        icon=":material/warning:",
                    )
                elif status == "caution":
                    st.info(
                        result.get("message")
                        or "Visually similar condition detected — compare the Top-2 symptoms below.",
                        icon=":material/compare:",
                    )

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{confidence:.1f}%", border=True)
                m2.metric("Top-1 vs Top-2 margin", f"{margin:.1f}%", border=True)
                if risk_data:
                    m3.metric("Quick risk score", f"{risk_data['risk_score']} / 100", border=True)
                else:
                    m3.metric("Quick risk score", "—", border=True)

                st.markdown("##### Top candidate probabilities")
                _render_top_predictions_chart(result.get("top_predictions", []))

                show_compare = st.toggle(
                    "Compare Top-1 vs Top-2 symptoms side by side",
                    value=(status == "caution"),
                    key=f"{mode}_compare_top2",
                )
                if show_compare:
                    _render_confusion_comparator(result.get("top_predictions", []))

                st.space("small")
                with st.container(horizontal=True):
                    if st.button(
                        "Simulate risk with weather",
                        icon=":material/shield:",
                        type="primary",
                        key=f"{mode}_go_risk",
                    ):
                        navigate_with_diagnosis(
                            "risk",
                            crop=result["crop"],
                            condition=result["condition"],
                            category=result["category"],
                            confidence=confidence,
                        )
                    if st.button(
                        "Open full treatment plan",
                        icon=":material/medication:",
                        key=f"{mode}_go_advisor",
                    ):
                        navigate_with_diagnosis(
                            "advisor",
                            crop=result["crop"],
                            condition=result["condition"],
                        )

    # Full-width Risk & Advisory + Field Tagging section below when diagnosis is ready
    bundle = st.session_state.get(bundle_key)
    if bundle is not None:
        result = bundle["prediction"]
        risk_data = bundle.get("risk")
        adv = bundle.get("advisory")

        st.space("small")
        tab_adv, tab_risk, tab_tag = st.tabs(
            [
                ":material/medical_services: Immediate care & symptoms",
                ":material/shield: Quick risk breakdown",
                ":material/bookmark_add: Tag field & save scan",
            ]
        )

        with tab_adv:
            if adv:
                c1, c2 = st.columns(2)
                with c1.container(border=True):
                    st.markdown("**Observed symptoms**")
                    for s in adv.get("symptoms", []):
                        st.markdown(f"- {s}")
                    st.caption(f"**Likely cause:** {adv.get('likely_cause', 'N/A')}")
                with c2.container(border=True):
                    st.markdown("**Immediate field actions**")
                    for a in adv.get("immediate_actions", []):
                        st.markdown(f"- {a}")
                    if is_pest and adv.get("ipm_actions"):
                        st.markdown("**IPM recommendations**")
                        for ipm in adv["ipm_actions"][:3]:
                            st.markdown(f"- {ipm}")
            else:
                st.info("No advisory entry available for this condition.")

        with tab_risk:
            if risk_data:
                rc1, rc2 = st.columns([1, 1.6])
                with rc1.container(border=True):
                    st.metric("Estimated risk score", f"{risk_data['risk_score']} / 100")
                    render_risk_badge(risk_data["risk_level"])
                    st.progress(min(risk_data["risk_score"] / 100.0, 1.0))
                    st.caption(risk_data.get("disclaimer", ""))
                with rc2.container(border=True):
                    factors_df = pd.DataFrame(risk_data["factors"]).sort_values("contribution", ascending=False)
                    if not factors_df.empty:
                        factor_order = factors_df["name"].tolist()
                        chart = (
                            alt.Chart(factors_df)
                            .mark_bar(cornerRadiusEnd=5, size=20)
                            .encode(
                                x=alt.X("contribution:Q", title="Points contributed"),
                                y=alt.Y("name:N", sort=factor_order, title=None, axis=alt.Axis(labelLimit=240)),
                                color=alt.condition(
                                    alt.datum.contribution >= 0,
                                    alt.value("#D97706"),
                                    alt.value("#16A34A"),
                                ),
                                tooltip=["name", "contribution", "explanation"],
                            )
                            .properties(height=210)
                        )
                        st.altair_chart(chart)
            else:
                st.warning(bundle.get("risk_error") or "Risk score unavailable.")

        with tab_tag:
            with st.container(border=True):
                st.caption(
                    "Your scan is saved automatically to History. Use this form to log an extra record "
                    "tagged with a specific field plot or city weather."
                )
                loc_col, btn_col = st.columns([2, 1], vertical_alignment="bottom")
                with loc_col:
                    field_loc = st.text_input(
                        "Field plot or city name",
                        placeholder="e.g., North Plot B or Pune",
                        key=f"{mode}_field_loc",
                    )
                with btn_col:
                    save_tagged = st.button(
                        "Save tagged record",
                        icon=":material/save:",
                        type="primary",
                        width="stretch",
                        key=f"{mode}_save_tagged_btn",
                    )

                include_weather = st.checkbox(
                    "Look up weather for this city when saving",
                    key=f"{mode}_include_weather",
                    help="The city name (not the photo) is sent to Open-Meteo. Leave off for private field labels.",
                )
                if save_tagged:
                    temp = hum = rain = None
                    if include_weather and field_loc.strip():
                        w_ok, w_data = api_client.fetch_weather(field_loc.strip())
                        if w_ok and isinstance(w_data, dict) and w_data.get("success"):
                            temp = w_data.get("temperature")
                            hum = w_data.get("humidity")
                            rain = w_data.get("rainfall")
                    payload = {
                        "crop": result["crop"],
                        "prediction": result["condition"],
                        "confidence": result["confidence"],
                        "risk_score": risk_data.get("risk_score") if risk_data else None,
                        "risk_level": risk_data.get("risk_level") if risk_data else None,
                        "temperature": temp,
                        "humidity": hum,
                        "rainfall": rain,
                        "location": field_loc.strip() or None,
                    }
                    ok_save, save_res = api_client.save_prediction(payload)
                    if ok_save:
                        st.toast("Tagged scan saved to History & Analytics!", icon=":material/check_circle:")
                        st.success("Saved tagged prediction record.")
                    else:
                        st.error(save_res)
