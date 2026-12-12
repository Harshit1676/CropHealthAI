"""CropHealth AI — Interactive Home & Overview Hub."""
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
from frontend.components import api_client
from frontend.components.ui_helpers import (
    PAGE_PATHS,
    load_local_evaluation_report,
    load_local_training_history,
    navigate_with_diagnosis,
    render_category_badge,
    render_risk_badge,
)
from ml.model_utils import parse_class_name

st.title("CropHealth AI", icon=":material/eco:")
st.caption(
    "Interactive crop disease & pest diagnostics, explainable weather-aware risk simulation, "
    "and actionable IPM treatment planning across Cashew, Cassava, Maize, and Tomato."
)

backend_ok = api_client.backend_status_banner()
health = api_client.check_health_cached() if backend_ok else None
stats_ok, stats = api_client.get_statistics_cached() if backend_ok else (False, None)
eval_report = load_local_evaluation_report()

# ---------------------------------------------------------------------------
# KPI Overview Row (native bordered metrics + trend sparkline)
# ---------------------------------------------------------------------------
sparkline_counts: list[int] | None = None
if stats_ok and stats and stats.get("predictions_over_time"):
    sparkline_counts = [int(item["count"]) for item in stats["predictions_over_time"]]

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(
        "Supported crops",
        len(config.KNOWN_CROPS),
        delta="Cashew · Cassava · Maize · Tomato",
        delta_color="off",
        delta_arrow="off",
        icon=":material/agriculture:",
        height="stretch",
        border=True,
    )
with k2:
    num_classes = health.get("num_classes", 22) if health else 22
    st.metric(
        "Disease & pest classes",
        num_classes or 22,
        delta="EfficientNetB0 classifier",
        delta_color="off",
        delta_arrow="off",
        icon=":material/category:",
        height="stretch",
        border=True,
    )
with k3:
    total_scans = stats.get("total_predictions", 0) if (stats_ok and stats) else 0
    st.metric(
        "Recorded scans",
        total_scans,
        delta="History database" if backend_ok else "Backend offline",
        delta_color="off",
        delta_arrow="off",
        chart_data=sparkline_counts if sparkline_counts and len(sparkline_counts) >= 2 else None,
        chart_type="area",
        icon=":material/history:",
        height="stretch",
        border=True,
    )
with k4:
    if eval_report and "accuracy" in eval_report:
        acc_pct = f"{eval_report['accuracy'] * 100:.1f}%"
        st.metric(
            "Validation accuracy",
            acc_pct,
            delta=f"F1 {eval_report.get('f1_score', 0) * 100:.1f}%",
            delta_color="normal",
            delta_arrow="off",
            icon=":material/verified:",
            height="stretch",
            border=True,
        )
    else:
        status_label = "Ready" if (health and health.get("model_loaded")) else ("Demo" if (health and health.get("demo_mode")) else "Offline")
        st.metric(
            "Model status",
            status_label,
            delta="Live inference" if (health and health.get("model_loaded")) else "Connect backend",
            delta_color="off",
            delta_arrow="off",
            icon=":material/memory:",
            height="stretch",
            border=True,
        )

# ---------------------------------------------------------------------------
# Interactive Workflow Launchpad
# ---------------------------------------------------------------------------
st.subheader("Interactive workflows", icon=":material/rocket_launch:")
launch_cols = st.columns(4)

launch_cards = [
    (
        "Scan leaf disease",
        ":material/biotech:",
        "Upload, snap from phone camera, or pick a sample leaf with live magnification.",
        "Open disease scanner",
        "disease",
        "primary",
    ),
    (
        "Identify crop pests",
        ":material/pest_control:",
        "Detect Fall Armyworm, Leaf Miner, Green Mite, Beetle, or Grasshopper with IPM steps.",
        "Open pest scanner",
        "pest",
        "secondary",
    ),
    (
        "Simulate field risk",
        ":material/shield:",
        "Move live weather & crop-stage sliders to test outbreak risk and compare scenarios.",
        "Open risk simulator",
        "risk",
        "secondary",
    ),
    (
        "Browse treatments",
        ":material/medication:",
        "Search all 22 conditions, track interactive action checklists, and export care sheets.",
        "Open treatment advisor",
        "advisor",
        "secondary",
    ),
]

for col, (title, icon, desc, btn_label, target_key, btn_type) in zip(launch_cols, launch_cards):
    with col.container(border=True, height="stretch"):
        st.markdown(f"#### {icon} {title}")
        st.caption(desc)
        if st.button(btn_label, type=btn_type, width="stretch", key=f"home_launch_{target_key}"):
            st.switch_page(PAGE_PATHS[target_key])

# ---------------------------------------------------------------------------
# Interactive Explorer Tabs (lazy-loaded with on_change="rerun")
# ---------------------------------------------------------------------------
tab_crops, tab_recent, tab_model = st.tabs(
    [
        ":material/spa: Crop & condition explorer",
        ":material/table_chart: Recent scans inspector",
        ":material/model_training: Model performance & training",
    ],
    on_change="rerun",
)

if tab_crops.open:
    with tab_crops:
        cond_ok, cond_list = api_client.list_advisory_conditions_cached() if backend_ok else (False, [])
        if not cond_ok:
            class_path = ROOT_DIR / "models" / "class_names.json"
            if class_path.is_file():
                raw_names = json.loads(class_path.read_text(encoding="utf-8"))
                cond_list = [
                    {"crop": parse_class_name(name)["crop"], "condition": parse_class_name(name)["condition"]}
                    for name in raw_names
                ]
            else:
                cond_list = []

        filter_row = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
        with filter_row:
            selected_crop = st.pills(
                "Choose crop",
                options=config.KNOWN_CROPS,
                default=config.KNOWN_CROPS[0],
                key="home_crop_pill",
            )
            cat_filter = st.segmented_control(
                "Category",
                options=["All", "Disease", "Pest", "Healthy"],
                default="All",
                key="home_cat_seg",
            )

        if selected_crop is None:
            selected_crop = config.KNOWN_CROPS[0]
        if cat_filter is None:
            cat_filter = "All"

        matching = []
        for item in cond_list:
            if item["crop"].lower() != selected_crop.lower():
                continue
            meta = parse_class_name(f"{item['crop']}_{item['condition']}")
            if cat_filter != "All" and meta["category"].lower() != cat_filter.lower():
                continue
            matching.append((item["crop"], item["condition"], meta["category"]))

        if not matching:
            st.info("No conditions match the active crop/category filter.")
        else:
            grid = st.columns(3)
            for idx, (crop_name, cond_name, cat) in enumerate(matching):
                with grid[idx % 3].container(border=True):
                    st.markdown(f"**{cond_name}**")
                    render_category_badge(cat)
                    if st.button(
                        "View care plan",
                        icon=":material/arrow_forward:",
                        width="stretch",
                        key=f"home_cond_{crop_name}_{cond_name}",
                    ):
                        navigate_with_diagnosis("advisor", crop=crop_name, condition=cond_name)

if tab_recent.open:
    with tab_recent:
        if not backend_ok:
            st.info("Start or connect the backend API to inspect recent field scans.")
        else:
            pred_ok, recent = api_client.get_predictions_cached(limit=15)
            if pred_ok and recent:
                df = pd.DataFrame(recent)
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                cols_keep = [c for c in ["timestamp", "crop", "prediction", "confidence", "risk_score", "risk_level", "location"] if c in df.columns]
                display_df = df[cols_keep]

                st.caption("Click any row below to inspect its details or jump directly to Risk Simulator / Treatment Advisor.")
                event = st.dataframe(
                    display_df,
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="home_recent_table",
                    column_config={
                        "timestamp": st.column_config.DatetimeColumn("Scanned at", format="MMM DD, HH:mm"),
                        "crop": st.column_config.TextColumn("Crop"),
                        "prediction": st.column_config.TextColumn("Condition"),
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
                        "risk_level": st.column_config.TextColumn("Risk level"),
                        "location": st.column_config.TextColumn("Location"),
                    },
                )
                selected_rows = event.selection.rows if event and event.selection else []
                if selected_rows:
                    row = display_df.iloc[selected_rows[0]]
                    with st.container(border=True):
                        c_info, c_act = st.columns([2, 1], vertical_alignment="center")
                        with c_info:
                            st.markdown(f"#### {row['crop']} — {row['prediction']}")
                            with st.container(horizontal=True):
                                meta = parse_class_name(f"{row['crop']}_{row['prediction']}")
                                render_category_badge(meta["category"])
                                if pd.notna(row.get("risk_level")):
                                    render_risk_badge(str(row["risk_level"]))
                            st.caption(
                                f"Confidence: **{row['confidence']:.1f}%** · "
                                f"Location: **{row['location'] if pd.notna(row.get('location')) else 'Unspecified'}**"
                            )
                        with c_act:
                            if st.button("Simulate risk", icon=":material/shield:", width="stretch", key="home_sel_risk"):
                                meta = parse_class_name(f"{row['crop']}_{row['prediction']}")
                                navigate_with_diagnosis(
                                    "risk",
                                    crop=str(row["crop"]),
                                    condition=str(row["prediction"]),
                                    category=meta["category"],
                                    confidence=float(row["confidence"]),
                                )
                            if st.button("Treatment plan", icon=":material/medication:", width="stretch", key="home_sel_adv"):
                                navigate_with_diagnosis(
                                    "advisor",
                                    crop=str(row["crop"]),
                                    condition=str(row["prediction"]),
                                )
            elif pred_ok:
                st.info("No predictions recorded yet. Run your first scan on **Disease detection**!")
            else:
                st.error(recent)

if tab_model.open:
    with tab_model:
        history = load_local_training_history()
        report = load_local_evaluation_report()

        if history is None and report is None:
            with st.container(border=True):
                st.markdown("#### EfficientNetB0 Two-Stage Transfer Learning Architecture")
                st.write(
                    "The classifier uses an **EfficientNetB0** backbone trained with a **10 + 5 epoch** "
                    "two-phase strategy (10 epochs of frozen feature extraction followed by 5 epochs of "
                    "low-learning-rate fine-tuning) across 22 crop health classes."
                )
                st.caption(
                    "Note: Detailed per-epoch charts appear automatically when `models/training_history.json` "
                    "and `models/evaluation_report.json` are present locally."
                )
        else:
            if history is not None:
                with st.container(border=True):
                    top_bar = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
                    with top_bar:
                        st.markdown("#### 10 + 5 Epoch Training Progression")
                        metric_choice = st.segmented_control(
                            "Metric",
                            options=["Accuracy", "Loss"],
                            default="Accuracy",
                            key="home_train_metric",
                            label_visibility="collapsed",
                        )
                    epochs = list(range(1, len(history.get("accuracy", [])) + 1))
                    if metric_choice == "Loss":
                        hist_df = pd.DataFrame(
                            {
                                "Epoch": epochs * 2,
                                "Value": history["loss"] + history["val_loss"],
                                "Split": ["Train loss"] * len(epochs) + ["Validation loss"] * len(epochs),
                            }
                        )
                        y_title = "Categorical cross-entropy loss"
                    else:
                        hist_df = pd.DataFrame(
                            {
                                "Epoch": epochs * 2,
                                "Value": [v * 100 for v in history["accuracy"]] + [v * 100 for v in history["val_accuracy"]],
                                "Split": ["Train accuracy"] * len(epochs) + ["Validation accuracy"] * len(epochs),
                            }
                        )
                        y_title = "Accuracy (%)"

                    line = (
                        alt.Chart(hist_df)
                        .mark_line(point=True, strokeWidth=2.5)
                        .encode(
                            x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                            y=alt.Y("Value:Q", title=y_title),
                            color=alt.Color("Split:N", legend=alt.Legend(orient="top")),
                            tooltip=["Epoch:Q", "Split:N", alt.Tooltip("Value:Q", format=".2f")],
                        )
                    )
                    phase_rule = (
                        alt.Chart(pd.DataFrame({"Epoch": [10.5]}))
                        .mark_rule(strokeDash=[5, 4], color="#D97706", strokeWidth=2)
                        .encode(x="Epoch:Q")
                    )
                    st.altair_chart((line + phase_rule).properties(height=280))
                    st.caption("Dashed orange line marks the transition from Phase 1 (10 frozen epochs) to Phase 2 (+5 fine-tuning epochs).")

            if report is not None and "classification_report" in report:
                with st.container(border=True):
                    st.markdown("#### Per-Class Validation F1 Score")
                    cls_rows = []
                    for cls_name, metrics_dict in report["classification_report"].items():
                        if cls_name in {"accuracy", "macro avg", "weighted avg"}:
                            continue
                        meta = parse_class_name(cls_name)
                        cls_rows.append(
                            {
                                "Class": meta["label"],
                                "Crop": meta["crop"],
                                "Category": meta["category"].capitalize(),
                                "F1 (%)": round(metrics_dict["f1-score"] * 100, 1),
                                "Precision (%)": round(metrics_dict["precision"] * 100, 1),
                                "Recall (%)": round(metrics_dict["recall"] * 100, 1),
                                "Support": int(metrics_dict["support"]),
                            }
                        )
                    cls_df = pd.DataFrame(cls_rows)
                    crop_pick = st.pills(
                        "Filter classes by crop",
                        options=["All", *config.KNOWN_CROPS],
                        default="All",
                        key="home_eval_crop",
                    )
                    view_df = (cls_df if crop_pick in (None, "All") else cls_df[cls_df["Crop"] == crop_pick]).sort_values("F1 (%)", ascending=False)
                    cls_order = view_df["Class"].tolist()
                    bar = (
                        alt.Chart(view_df)
                        .mark_bar(cornerRadiusEnd=5, size=18)
                        .encode(
                            x=alt.X("F1 (%):Q", scale=alt.Scale(domain=[0, 100])),
                            y=alt.Y("Class:N", sort=cls_order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                            color=alt.Color("Crop:N", legend=alt.Legend(orient="top")),
                            tooltip=["Class", "Category", "F1 (%)", "Precision (%)", "Recall (%)", "Support"],
                        )
                        .properties(height=max(240, len(view_df) * 28))
                    )
                    st.altair_chart(bar)
