"""Shared UI helpers, theme-native badges, image telemetry, and sample loaders."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.model_utils import parse_class_name  # noqa: E402

CURATED_SAMPLES_DIR = ROOT_DIR / "frontend" / "assets" / "samples"
LOCAL_TEST_IMAGES_DIR = ROOT_DIR / "test_images"

PAGE_PATHS = {
    "home": "app_pages/overview.py",
    "disease": "app_pages/disease_detection.py",
    "pest": "app_pages/pest_detection.py",
    "risk": "app_pages/risk_assessment.py",
    "advisor": "app_pages/treatment_advisor.py",
    "history": "app_pages/history_analytics.py",
}

CURATED_SAMPLE_META = {
    "cashew_anthracnose.jpg": ("Cashew", "Anthracnose", "disease"),
    "cashew_leaf_miner.jpg": ("Cashew", "Leaf Miner", "pest"),
    "cassava_mosaic.jpg": ("Cassava", "Mosaic", "disease"),
    "cassava_green_mite.jpg": ("Cassava", "Green Mite", "pest"),
    "maize_leaf_blight.jpg": ("Maize", "Leaf Blight", "disease"),
    "maize_fall_armyworm.jpg": ("Maize", "Fall Armyworm", "pest"),
    "tomato_leaf_blight.jpg": ("Tomato", "Leaf Blight", "disease"),
    "tomato_healthy.jpg": ("Tomato", "Healthy", "healthy"),
}

WEATHER_PRESETS: dict[str, dict[str, Any]] = {
    "Dry & Sunny": {"temperature": 31.0, "humidity": 42.0, "rainfall": 0.0, "icon": ":material/wb_sunny:"},
    "Warm & Humid": {"temperature": 27.5, "humidity": 82.0, "rainfall": 6.0, "icon": ":material/water_drop:"},
    "Heavy Monsoon": {"temperature": 25.0, "humidity": 93.0, "rainfall": 35.0, "icon": ":material/thunderstorm:"},
    "Cool & Mild": {"temperature": 18.0, "humidity": 58.0, "rainfall": 1.0, "icon": ":material/air:"},
}


def init_shared_state() -> None:
    """Initialize cross-page session state keys once."""
    defaults: dict[str, Any] = {
        "active_diagnosis": None,
        "advisor_crop": None,
        "advisor_condition": None,
        "risk_prefill": None,
        "risk_baseline": None,
        "action_checklist": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def risk_color(level: Optional[str]) -> str:
    mapping = {
        "Low": "green",
        "Medium": "yellow",
        "Moderate": "yellow",
        "High": "orange",
        "Critical": "red",
        "Severe": "red",
    }
    return mapping.get(str(level or "").strip(), "gray")


def category_color(category: Optional[str]) -> str:
    mapping = {
        "healthy": "green",
        "pest": "orange",
        "disease": "red",
    }
    return mapping.get(str(category or "").lower().strip(), "gray")


def render_risk_badge(level: Optional[str]) -> None:
    clean = str(level or "Unknown").strip()
    icon = {
        "Low": ":material/verified_user:",
        "Medium": ":material/warning:",
        "Moderate": ":material/warning:",
        "High": ":material/priority_high:",
        "Critical": ":material/gpp_maybe:",
        "Severe": ":material/gpp_maybe:",
    }.get(clean, ":material/help:")
    st.badge(f"{clean} risk", icon=icon, color=risk_color(clean))


def render_category_badge(category: Optional[str]) -> None:
    clean = str(category or "unknown").lower().strip()
    icon = {
        "healthy": ":material/eco:",
        "pest": ":material/pest_control:",
        "disease": ":material/coronavirus:",
    }.get(clean, ":material/label:")
    st.badge(clean.capitalize(), icon=icon, color=category_color(clean))


def render_status_badge(status: Optional[str]) -> None:
    clean = str(status or "confident").lower().strip()
    props = {
        "confident": ("High confidence", ":material/check_circle:", "green"),
        "caution": ("Visually similar class", ":material/warning:", "orange"),
        "uncertain": ("Uncertain — retake suggested", ":material/error:", "red"),
        "demo": ("Demo prediction", ":material/science:", "blue"),
    }
    label, icon, color = props.get(clean, ("Status", ":material/info:", "gray"))
    st.badge(label, icon=icon, color=color)


def navigate_with_diagnosis(
    target_key: str,
    *,
    crop: str,
    condition: str,
    category: str = "disease",
    confidence: float = 85.0,
) -> None:
    """Populate shared context and jump to Risk Simulator or Treatment Advisor."""
    if target_key == "advisor":
        st.session_state["advisor_crop"] = crop
        st.session_state["advisor_condition"] = condition
    elif target_key == "risk":
        st.session_state["risk_prefill"] = {
            "crop": crop,
            "condition": condition,
            "category": category,
            "confidence": float(confidence),
        }
    st.switch_page(PAGE_PATHS[target_key])


@st.cache_data(ttl="10m", show_spinner=False)
def get_sample_catalog(include_local_test: bool = False) -> list[dict[str, str]]:
    """Return bundled sample specimens (and optionally all local test_images)."""
    items: list[dict[str, str]] = []

    if CURATED_SAMPLES_DIR.is_dir():
        for filename, (crop, condition, category) in CURATED_SAMPLE_META.items():
            path = CURATED_SAMPLES_DIR / filename
            if path.is_file():
                items.append(
                    {
                        "id": f"curated:{filename}",
                        "label": f"{crop} — {condition}",
                        "crop": crop,
                        "condition": condition,
                        "category": category,
                        "path": str(path),
                        "source": "curated",
                    }
                )

    if include_local_test and LOCAL_TEST_IMAGES_DIR.is_dir():
        for class_dir in sorted(LOCAL_TEST_IMAGES_DIR.iterdir()):
            if not class_dir.is_dir():
                continue
            first_img = next(
                (p for p in sorted(class_dir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
                None,
            )
            if first_img is None:
                continue
            meta = parse_class_name(class_dir.name)
            items.append(
                {
                    "id": f"local:{class_dir.name}",
                    "label": meta["label"],
                    "crop": meta["crop"],
                    "condition": meta["condition"],
                    "category": meta["category"],
                    "path": str(first_img),
                    "source": "local_test",
                }
            )

    return items


def has_local_test_images() -> bool:
    return LOCAL_TEST_IMAGES_DIR.is_dir() and any(LOCAL_TEST_IMAGES_DIR.iterdir())


def analyze_image_telemetry(image: Image.Image) -> dict[str, Any]:
    """Compute basic specimen lighting, resolution, and sharpness metrics."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    gray = rgb.convert("L")
    arr = np.asarray(gray, dtype=np.float32)
    mean_brightness = float(arr.mean())
    contrast_std = float(arr.std())
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    sharpness = float(edges.mean())

    issues: list[str] = []
    if min(width, height) < 160:
        issues.append("Low resolution — move closer to the leaf")
    if mean_brightness < 55:
        issues.append("Low lighting — try increasing brightness")
    elif mean_brightness > 215:
        issues.append("Overexposed — glare may hide leaf spots")
    if sharpness < 6.0:
        issues.append("Soft focus — sharper framing improves accuracy")

    quality = "Good" if not issues else "Check framing"
    return {
        "width": width,
        "height": height,
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast_std, 1),
        "sharpness": round(sharpness, 1),
        "quality": quality,
        "hints": issues,
    }


def apply_image_transforms(
    image: Image.Image,
    rotation_deg: int = 0,
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> Image.Image:
    """Apply non-destructive orientation and exposure adjustments."""
    out = image.convert("RGB")
    if rotation_deg % 360 != 0:
        out = out.rotate(-rotation_deg, expand=True)
    if abs(brightness - 1.0) > 1e-2:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if abs(contrast - 1.0) > 1e-2:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    return out


def image_to_jpeg_bytes(image: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_care_sheet_markdown(crop: str, condition: str, adv: dict[str, Any]) -> str:
    """Build a printable Markdown care sheet for Treatment Advisor downloads."""
    lines = [
        f"# CropHealth AI — Field Care Sheet",
        f"",
        f"**Crop:** {crop}  ",
        f"**Condition:** {condition}  ",
        f"**Category:** {str(adv.get('category', 'disease')).capitalize()}",
        f"",
        f"## Likely Cause",
        f"{adv.get('likely_cause', 'N/A')}",
        f"",
        f"## Key Symptoms",
        *[f"- {s}" for s in adv.get("symptoms", [])],
        f"",
        f"## Immediate Actions",
        *[f"- [ ] {a}" for a in adv.get("immediate_actions", [])],
        f"",
        f"## Integrated Pest Management (IPM)",
        *[f"- [ ] {a}" for a in adv.get("ipm_actions", [])],
        f"",
        f"## Prevention",
        *[f"- {p}" for p in adv.get("prevention", [])],
        f"",
        f"## General Treatment Guidance",
        f"{adv.get('general_treatment', '')}",
        f"",
        f"## Monitoring Schedule",
        *[f"- {m}" for m in adv.get("monitoring", [])],
        f"",
        f"> *Safety reminder: Always follow pesticide product labels and local agricultural extension guidelines.*",
    ]
    return "\n".join(lines)


@st.cache_data(ttl="10m", show_spinner=False)
def load_local_training_history() -> Optional[dict[str, list[float]]]:
    path = ROOT_DIR / "models" / "training_history.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl="10m", show_spinner=False)
def load_local_evaluation_report() -> Optional[dict[str, Any]]:
    path = ROOT_DIR / "models" / "evaluation_report.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
