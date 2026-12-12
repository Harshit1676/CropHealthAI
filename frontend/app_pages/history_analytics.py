"""CropHealth AI — Interactive History & Analytics Dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt
import pandas as pd
import streamlit as st

from frontend.components import api_client
from frontend.components.ui_helpers import (
    navigate_with_diagnosis,
    render_category_badge,
    render_risk_badge,
)
from ml.model_utils import parse_class_name

st.title("History & analytics", icon=":material/analytics:")
st.caption(
    "Filter recorded field scans, explore crop/disease/risk distributions with interactive charts, "
    "inspect any prediction row, and export reports."
)

backend_ok = api_client.backend_status_banner()
if not backend_ok:
    st.stop()

pred_ok, predictions = api_client.get_predictions_cached(limit=500)
if not pred_ok:
    st.error(predictions)
    st.stop()

if not predictions:
    st.info(
        "No predictions recorded yet. Run a scan on **Disease detection** or **Pest detection**, "
        "or log a scenario in **Risk simulator**.",
        icon=":material/info:",
    )
    st.stop()

raw_df = pd.DataFrame(predictions)
raw_df["timestamp_dt"] = pd.to_datetime(raw_df["timestamp"], errors="coerce", utc=True)
raw_df["date"] = raw_df["timestamp_dt"].dt.strftime("%Y-%m-%d")
raw_df["Category"] = [
    parse_class_name(f"{r['crop']}_{r['prediction']}")["category"].capitalize()
    for _, r in raw_df.iterrows()
]
raw_df["risk_level_clean"] = raw_df["risk_level"].fillna("Unscored").astype(str)

# ---------------------------------------------------------------------------
# Interactive Filter Bar
# ---------------------------------------------------------------------------
with st.container(border=True):
    hdr = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
    with hdr:
        st.subheader("Filter scans", icon=":material/filter_list:")
        if st.button("Refresh data", icon=":material/refresh:", key="hist_refresh_btn"):
            api_client.clear_history_cache()
            st.rerun()

    f1, f2, f3 = st.columns([1.2, 1.2, 1])
    with f1:
        all_crops = sorted(raw_df["crop"].dropna().unique().tolist())
        sel_crops = st.pills(
            "Crops",
            options=all_crops,
            default=all_crops,
            selection_mode="multi",
            key="hist_crops",
        )
    with f2:
        all_cats = ["Disease", "Pest", "Healthy"]
        sel_cats = st.pills(
            "Categories",
            options=all_cats,
            default=all_cats,
            selection_mode="multi",
            key="hist_cats",
        )
    with f3:
        min_conf = st.slider("Minimum confidence (%)", 0, 100, 0, key="hist_min_conf")

    f4, f5 = st.columns([1.4, 1], vertical_alignment="bottom")
    with f4:
        risk_opts = sorted(raw_df["risk_level_clean"].unique().tolist())
        sel_risks = st.pills(
            "Risk levels",
            options=risk_opts,
            default=risk_opts,
            selection_mode="multi",
            key="hist_risks",
        )
    with f5:
        query = st.text_input(
            "Search condition or location",
            placeholder="Filter by name or field...",
            key="hist_search",
        )

filtered_df = raw_df.copy()
if sel_crops:
    filtered_df = filtered_df[filtered_df["crop"].isin(sel_crops)]
else:
    filtered_df = filtered_df.iloc[0:0]

if sel_cats:
    filtered_df = filtered_df[filtered_df["Category"].isin(sel_cats)]
else:
    filtered_df = filtered_df.iloc[0:0]

if sel_risks:
    filtered_df = filtered_df[filtered_df["risk_level_clean"].isin(sel_risks)]
else:
    filtered_df = filtered_df.iloc[0:0]

filtered_df = filtered_df[filtered_df["confidence"] >= min_conf]

if query.strip():
    q = query.strip().lower()
    filtered_df = filtered_df[
        filtered_df["prediction"].astype(str).str.lower().str.contains(q, na=False)
        | filtered_df["location"].fillna("").astype(str).str.lower().str.contains(q, na=False)
        | filtered_df["crop"].astype(str).str.lower().str.contains(q, na=False)
    ]

# ---------------------------------------------------------------------------
# KPI Summary Row
# ---------------------------------------------------------------------------
daily_counts = (
    filtered_df.dropna(subset=["date"])
    .groupby("date")
    .size()
    .sort_index()
    .tolist()
    if not filtered_df.empty
    else []
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Matching scans",
    len(filtered_df),
    chart_data=daily_counts if len(daily_counts) >= 2 else None,
    chart_type="bar",
    height="stretch",
    border=True,
)
k2.metric("Diseases", int((filtered_df["Category"] == "Disease").sum()), height="stretch", border=True)
k3.metric("Pests", int((filtered_df["Category"] == "Pest").sum()), height="stretch", border=True)
k4.metric("Healthy", int((filtered_df["Category"] == "Healthy").sum()), height="stretch", border=True)
avg_conf = f"{filtered_df['confidence'].mean():.1f}%" if not filtered_df.empty else "—"
k5.metric("Avg confidence", avg_conf, height="stretch", border=True)

if filtered_df.empty:
    st.warning("No scan records match your active filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Interactive Altair Analytics (theme-aware, zero Plotly dependency)
# ---------------------------------------------------------------------------
cat_scale = alt.Scale(
    domain=["Disease", "Pest", "Healthy"],
    range=["#DC2626", "#D97706", "#16A34A"],
)
_risk_palette = {
    "Low": "#16A34A",
    "Medium": "#D97706",
    "Moderate": "#D97706",
    "High": "#EA580C",
    "Critical": "#DC2626",
    "Severe": "#DC2626",
    "Unscored": "#64748B",
}

r1c1, r1c2 = st.columns(2, gap="large")
with r1c1.container(border=True):
    st.subheader("Top detected conditions", icon=":material/bar_chart:")
    cond_df = (
        filtered_df.groupby(["prediction", "Category"])
        .size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=False)
        .head(12)
    )
    cond_order = cond_df["prediction"].tolist()
    cond_chart = (
        alt.Chart(cond_df)
        .mark_bar(cornerRadiusEnd=5, size=20)
        .encode(
            x=alt.X("Count:Q", title="Scans", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("prediction:N", sort=cond_order, title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.Color("Category:N", scale=cat_scale, legend=alt.Legend(orient="top")),
            tooltip=["prediction", "Category", "Count"],
        )
        .properties(height=max(260, len(cond_df) * 28))
    )
    st.altair_chart(cond_chart)

with r1c2.container(border=True):
    st.subheader("Crop health breakdown", icon=":material/stacked_bar_chart:")
    crop_df = filtered_df.groupby(["crop", "Category"]).size().reset_index(name="Count")
    crop_chart = (
        alt.Chart(crop_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("crop:N", title="Crop"),
            y=alt.Y("Count:Q", title="Scans", axis=alt.Axis(tickMinStep=1, format="d")),
            color=alt.Color("Category:N", scale=cat_scale, legend=alt.Legend(orient="top")),
            tooltip=["crop", "Category", "Count"],
        )
        .properties(height=300)
    )
    st.altair_chart(crop_chart)

r2c1, r2c2 = st.columns(2, gap="large")
with r2c1.container(border=True):
    st.subheader("Risk level distribution", icon=":material/donut_large:")
    risk_df = filtered_df.groupby("risk_level_clean").size().reset_index(name="Count")
    present_risks = risk_df["risk_level_clean"].tolist()
    risk_scale = alt.Scale(
        domain=present_risks,
        range=[_risk_palette.get(r, "#64748B") for r in present_risks],
    )
    risk_chart = (
        alt.Chart(risk_df)
        .mark_arc(innerRadius=58, cornerRadius=4)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "risk_level_clean:N",
                title="Risk level",
                scale=risk_scale,
                legend=alt.Legend(orient="right"),
            ),
            tooltip=[
                alt.Tooltip("risk_level_clean:N", title="Risk level"),
                alt.Tooltip("Count:Q", title="Scans"),
            ],
        )
        .properties(height=270)
    )
    st.altair_chart(risk_chart)

with r2c2.container(border=True):
    st.subheader("Scan activity over time", icon=":material/timeline:")
    time_df = (
        filtered_df.dropna(subset=["date"])
        .groupby("date")
        .agg(Scans=("id", "count"), Avg_Confidence=("confidence", "mean"))
        .reset_index()
        .sort_values("date")
    )
    if not time_df.empty:
        time_chart = (
            alt.Chart(time_df)
            .mark_area(line={"strokeWidth": 2.5}, point=True, opacity=0.25)
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("Scans:Q", title="Scans recorded", axis=alt.Axis(tickMinStep=1, format="d")),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("Scans:Q", title="Scans"),
                    alt.Tooltip("Avg_Confidence:Q", title="Avg confidence (%)", format=".1f"),
                ],
            )
            .properties(height=270)
        )
        st.altair_chart(time_chart)
    else:
        st.info("Not enough timestamped scans to plot a timeline.")

# ---------------------------------------------------------------------------
# Interactive Scan Explorer & Export
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Prediction records explorer", icon=":material/table_view:")
    st.caption("Select any row to inspect environmental context or open it in Risk Simulator / Treatment Advisor.")

    display_cols = [
        c
        for c in [
            "timestamp_dt",
            "crop",
            "prediction",
            "Category",
            "confidence",
            "risk_score",
            "risk_level_clean",
            "location",
            "temperature",
            "humidity",
            "rainfall",
        ]
        if c in filtered_df.columns
    ]
    table_df = filtered_df[display_cols].reset_index(drop=True)

    selection = st.dataframe(
        table_df,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="hist_table",
        column_config={
            "timestamp_dt": st.column_config.DatetimeColumn("Scanned at", format="MMM DD, YYYY HH:mm"),
            "crop": st.column_config.TextColumn("Crop"),
            "prediction": st.column_config.TextColumn("Condition"),
            "Category": st.column_config.TextColumn("Category"),
            "confidence": st.column_config.ProgressColumn(
                "Confidence",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score",
                format="%.1f",
                min_value=0,
                max_value=100,
                color="auto-inverse",
            ),
            "risk_level_clean": st.column_config.TextColumn("Risk level"),
            "location": st.column_config.TextColumn("Location"),
            "temperature": st.column_config.NumberColumn("Temp (°C)", format="%.1f"),
            "humidity": st.column_config.NumberColumn("Humidity (%)", format="%.0f"),
            "rainfall": st.column_config.NumberColumn("Rain (mm)", format="%.1f"),
        },
    )

    selected_rows = selection.selection.rows if selection and selection.selection else []
    if selected_rows:
        row = table_df.iloc[selected_rows[0]]
        with st.container(border=True):
            c_detail, c_btns = st.columns([2, 1], vertical_alignment="center")
            with c_detail:
                st.markdown(f"#### {row['crop']} — {row['prediction']}")
                with st.container(horizontal=True):
                    render_category_badge(str(row["Category"]).lower())
                    if row["risk_level_clean"] != "Unscored":
                        render_risk_badge(str(row["risk_level_clean"]))
                weather_parts = []
                if pd.notna(row.get("temperature")):
                    weather_parts.append(f"Temp: {row['temperature']:.1f}°C")
                if pd.notna(row.get("humidity")):
                    weather_parts.append(f"Humidity: {row['humidity']:.0f}%")
                if pd.notna(row.get("rainfall")):
                    weather_parts.append(f"Rain: {row['rainfall']:.1f} mm")
                weather_text = " · ".join(weather_parts) if weather_parts else "No weather logged"
                loc_text = row["location"] if pd.notna(row.get("location")) and row["location"] else "Unspecified"
                st.caption(
                    f"Confidence: **{row['confidence']:.1f}%** · Location: **{loc_text}** · {weather_text}"
                )
            with c_btns:
                if st.button("Simulate risk", icon=":material/shield:", width="stretch", key="hist_sel_risk"):
                    navigate_with_diagnosis(
                        "risk",
                        crop=str(row["crop"]),
                        condition=str(row["prediction"]),
                        category=str(row["Category"]).lower(),
                        confidence=float(row["confidence"]),
                    )
                if st.button("Treatment plan", icon=":material/medication:", width="stretch", key="hist_sel_adv"):
                    navigate_with_diagnosis(
                        "advisor",
                        crop=str(row["crop"]),
                        condition=str(row["prediction"]),
                    )

    export_df = filtered_df.drop(columns=["timestamp_dt"], errors="ignore")
    with st.container(horizontal=True):
        st.download_button(
            "Download CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="crophealth_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.download_button(
            "Download JSON",
            data=export_df.to_json(orient="records", indent=2).encode("utf-8"),
            file_name="crophealth_predictions.json",
            mime="application/json",
            icon=":material/code:",
        )
