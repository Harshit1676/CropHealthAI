"""CropHealth AI — Interactive What-If Risk Simulator."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt
import pandas as pd
import streamlit as st

import config
from backend.risk_engine import calculate_risk
from frontend.components import api_client
from frontend.components.ui_helpers import (
    WEATHER_PRESETS,
    navigate_with_diagnosis,
    render_category_badge,
    render_risk_badge,
)
from ml.model_utils import parse_class_name

st.title("Weather & risk simulator", icon=":material/partly_cloudy_day:")
st.caption(
    "Adjust crop condition, detection confidence, weather, and growth stage to simulate "
    "an Explainable Crop Health Risk Score in real time."
)

class_path = ROOT_DIR / "models" / "class_names.json"
if class_path.is_file():
    conditions = [parse_class_name(n) for n in json.loads(class_path.read_text(encoding="utf-8"))]
else:
    conditions = [{"crop": c, "condition": "Healthy"} for c in config.KNOWN_CROPS]

crops = sorted({c["crop"] for c in conditions})

# Apply incoming cross-page prefill cleanly before widgets render
prefill = st.session_state.get("risk_prefill")
if isinstance(prefill, dict):
    if prefill.get("crop") in crops:
        st.session_state["risk_crop"] = prefill["crop"]
        crop_conds = [c["condition"] for c in conditions if c["crop"] == prefill["crop"]]
        # Case-insensitive condition match
        match = next(
            (opt for opt in crop_conds if opt.lower() == str(prefill.get("condition", "")).lower()),
            crop_conds[0] if crop_conds else "Healthy",
        )
        st.session_state["risk_condition"] = match
    st.session_state["risk_conf"] = int(round(float(prefill.get("confidence", 85.0))))
    st.session_state["risk_prefill"] = None

st.session_state.setdefault("risk_crop", crops[0])
st.session_state.setdefault("risk_conf", 85)
st.session_state.setdefault("risk_stage", "Vegetative")
st.session_state.setdefault("risk_hist", "Medium")
st.session_state.setdefault("risk_temp", 26.0)
st.session_state.setdefault("risk_humidity", 65.0)
st.session_state.setdefault("risk_rainfall", 2.0)


def _apply_weather_preset() -> None:
    preset_name = st.session_state.get("risk_weather_preset")
    if preset_name in WEATHER_PRESETS:
        preset = WEATHER_PRESETS[preset_name]
        st.session_state["risk_temp"] = float(preset["temperature"])
        st.session_state["risk_humidity"] = float(preset["humidity"])
        st.session_state["risk_rainfall"] = float(preset["rainfall"])
        st.session_state.pop("field_weather_snapshot", None)
        st.session_state.pop("field_weather_clamped", None)


def _pin_baseline_callback(score: float, level: str, crop_stage: str, humidity: float) -> None:
    st.session_state["risk_baseline"] = {
        "risk_score": score,
        "risk_level": level,
        "label": f"{crop_stage}, {humidity:.0f}% RH",
    }
    st.session_state["risk_pin_just_set"] = True


def _clear_baseline_callback() -> None:
    st.session_state["risk_baseline"] = None


@st.fragment
def _risk_simulator_workspace() -> None:
    if st.session_state.pop("risk_pin_just_set", False):
        st.toast("Baseline scenario pinned — adjust sliders to compare!", icon=":material/push_pin:")
    col_input, col_weather = st.columns(2, gap="large")

    with col_input.container(border=True):
        st.subheader("Crop & condition", icon=":material/eco:")
        crop = st.selectbox("Crop", crops, key="risk_crop")
        options = [c["condition"] for c in conditions if c["crop"] == crop] or ["Healthy"]
        if st.session_state.get("risk_condition") not in options:
            st.session_state["risk_condition"] = options[0]
        condition = st.selectbox("Detected condition", options, key="risk_condition")

        category = parse_class_name(f"{crop}_{condition}")["category"]
        render_category_badge(category)

        confidence = st.slider("Detection confidence (%)", 0, 100, key="risk_conf")
        crop_stage = st.segmented_control(
            "Crop growth stage",
            options=["Seedling", "Vegetative", "Flowering", "Fruiting", "Maturity"],
            key="risk_stage",
        )
        if crop_stage is None:
            crop_stage = "Vegetative"

        historical_risk = st.segmented_control(
            "Historical field occurrence risk",
            options=["Low", "Medium", "High"],
            key="risk_hist",
        )
        if historical_risk is None:
            historical_risk = "Medium"

    with col_weather.container(border=True):
        st.subheader("Weather scenario", icon=":material/partly_cloudy_day:")

        st.pills(
            "Quick weather presets",
            options=list(WEATHER_PRESETS.keys()),
            format_func=lambda name: f"{WEATHER_PRESETS[name]['icon']} {name}",
            key="risk_weather_preset",
            on_change=_apply_weather_preset,
        )

        with st.form("risk_weather_lookup"):
            location = st.text_input(
                "City or town",
                placeholder="e.g. Jalandhar, IN",
                max_chars=100,
                key="risk_location",
            )
            fetch_btn = st.form_submit_button("Get current weather", icon=":material/cloud_download:", width="stretch")
        st.caption("City-level estimates from [Open-Meteo](https://open-meteo.com/). The city you enter is sent to the provider; no GPS or photo is sent.")

        if fetch_btn:
            st.session_state.pop("field_weather_snapshot", None)
            st.session_state.pop("field_weather_clamped", None)
            with st.spinner("Looking up weather…"):
                ok_w, weather_data = api_client.fetch_weather(location)
            if ok_w:
                st.session_state["field_weather_snapshot"] = weather_data
                limits = {
                    "risk_temp": ("temperature", -5.0, 50.0),
                    "risk_humidity": ("humidity", 0.0, 100.0),
                    "risk_rainfall": ("rainfall", 0.0, 150.0),
                }
                for key, (field, low, high) in limits.items():
                    value = float(weather_data[field])
                    clamped = max(low, min(high, value))
                    st.session_state[key] = clamped
                    if clamped != value:
                        st.session_state["field_weather_clamped"] = True
            else:
                st.warning(str(weather_data))

        snapshot = st.session_state.get("field_weather_snapshot")
        if snapshot:
            st.text(snapshot["location"])
            temp_col, hum_col, rain_col = st.columns(3)
            temp_col.metric("Air temp.", f"{snapshot['temperature']:.1f} °C")
            hum_col.metric("Humidity", f"{snapshot['humidity']:.0f}%")
            rain_col.metric("Rain · 24h", f"{snapshot['rainfall']:.1f} mm")
            st.caption("Weather filled the sliders below. You can adjust them to compare scenarios.")
            if st.session_state.get("field_weather_clamped"):
                st.warning("One or more readings were outside the simulator range. The cards show the original readings.")

        temperature = st.slider("Temperature (°C)", min_value=-5.0, max_value=50.0, step=0.5, key="risk_temp")
        humidity = st.slider("Relative humidity (%)", min_value=0.0, max_value=100.0, step=1.0, key="risk_humidity")
        rainfall = st.slider("Rainfall, last 24h (mm)", min_value=0.0, max_value=150.0, step=1.0, key="risk_rainfall")

    payload = {
        "crop": crop,
        "condition": condition,
        "category": category,
        "confidence": float(confidence),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "rainfall": float(rainfall),
        "crop_stage": crop_stage,
        "historical_risk": historical_risk,
    }
    result = calculate_risk(**payload)

    score = float(result["risk_score"])
    level = result["risk_level"]
    baseline = st.session_state.get("risk_baseline")

    delta_str = None
    if isinstance(baseline, dict):
        diff = round(score - float(baseline["risk_score"]), 1)
        sign = "+" if diff > 0 else ""
        delta_str = f"{sign}{diff} vs baseline ({baseline['label']})"

    st.space("small")
    res_left, res_right = st.columns([1, 1.45], gap="large")

    with res_left.container(border=True):
        st.subheader("Live risk score", icon=":material/speed:")
        st.metric(
            "Explainable risk score",
            f"{score:.1f} / 100",
            delta=delta_str,
            delta_color="inverse" if delta_str else "off",
        )
        render_risk_badge(level)
        if isinstance(baseline, dict):
            before, now = st.columns(2)
            before.metric("Pinned baseline", f"{float(baseline['risk_score']):.1f}")
            now.metric("Current scenario", f"{score:.1f}")
            st.caption("Adjust temperature, humidity, or crop stage to see the comparison update.")

        gauge_color = {
            "Low": "#16A34A",
            "Medium": "#D97706",
            "High": "#EA580C",
            "Critical": "#DC2626",
        }.get(level, "#D97706")

        gauge_df = pd.DataFrame(
            {
                "Part": ["Risk", "Remaining"],
                "Value": [score, max(0.0, 100.0 - score)],
            }
        )
        donut = (
            alt.Chart(gauge_df)
            .mark_arc(innerRadius=54, outerRadius=78, cornerRadius=6)
            .encode(
                theta=alt.Theta("Value:Q"),
                color=alt.Color(
                    "Part:N",
                    scale=alt.Scale(domain=["Risk", "Remaining"], range=[gauge_color, "#33415533"]),
                    legend=None,
                ),
                tooltip=["Part", alt.Tooltip("Value:Q", format=".1f")],
            )
            .properties(height=180)
        )
        st.altair_chart(donut)

        pin_col, clr_col = st.columns(2)
        with pin_col:
            st.button(
                "Pin as baseline",
                icon=":material/push_pin:",
                width="stretch",
                key="risk_pin_btn",
                on_click=_pin_baseline_callback,
                args=(score, level, crop_stage, humidity),
            )
        with clr_col:
            st.button(
                "Clear baseline",
                icon=":material/clear:",
                width="stretch",
                disabled=baseline is None,
                key="risk_clear_pin_btn",
                on_click=_clear_baseline_callback,
            )

        st.caption(result.get("disclaimer", ""))

    with res_right.container(border=True):
        st.subheader("Explainable factor breakdown", icon=":material/bar_chart:")
        factors_df = pd.DataFrame(result["factors"]).sort_values("contribution", ascending=False)
        if not factors_df.empty:
            factor_order = factors_df["name"].tolist()
            factor_chart = (
                alt.Chart(factors_df)
                .mark_bar(cornerRadiusEnd=6, size=22)
                .encode(
                    x=alt.X("contribution:Q", title="Score contribution (pts)"),
                    y=alt.Y("name:N", sort=factor_order, title=None, axis=alt.Axis(labelLimit=260)),
                    color=alt.condition(
                        alt.datum.contribution >= 0,
                        alt.value("#EA580C"),
                        alt.value("#16A34A"),
                    ),
                    tooltip=[
                        alt.Tooltip("name:N", title="Factor"),
                        alt.Tooltip("contribution:Q", title="Points", format="+.1f"),
                        alt.Tooltip("explanation:N", title="Explanation"),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(factor_chart)

        for factor in result["factors"]:
            pts = float(factor["contribution"])
            sign = "+" if pts >= 0 else ""
            st.markdown(f"**{factor['name']}** (`{sign}{pts:.1f} pts`) — {factor['explanation']}")

    with st.container(border=True):
        st.subheader("Recommended actions", icon=":material/checklist:")
        for action in result["recommended_actions"]:
            st.markdown(f"- {action}")

        with st.container(horizontal=True):
            if st.button(
                "Log simulation to History",
                type="primary",
                icon=":material/save:",
                key="risk_save_btn",
            ):
                save_payload = {
                    "crop": crop,
                    "prediction": condition,
                    "confidence": float(confidence),
                    "risk_score": score,
                    "risk_level": level,
                    "temperature": float(temperature),
                    "humidity": float(humidity),
                    "rainfall": float(rainfall),
                    "location": snapshot["location"] if snapshot else None,
                }
                ok_s, err_s = api_client.save_prediction(save_payload)
                if ok_s:
                    st.toast("Risk simulation saved to History & Analytics!", icon=":material/check_circle:")
                else:
                    st.error(err_s)

            if st.button(
                "View treatment advisor",
                icon=":material/medication:",
                key="risk_go_adv_btn",
            ):
                navigate_with_diagnosis("advisor", crop=crop, condition=condition)


_risk_simulator_workspace()
