"""Interactive leaf lesion magnifier built with Streamlit Custom Components v2."""
from __future__ import annotations

import base64
import io

import streamlit as st
from PIL import Image

_LOUPE_HTML = """
<div class="loupe-shell">
  <div class="loupe-toolbar">
    <div class="loupe-meta">
      <span class="loupe-title">Leaf Lesion Inspector</span>
      <span class="loupe-coords" id="coords">Move or drag over leaf to zoom</span>
    </div>
    <div class="loupe-controls" role="group" aria-label="Magnification level">
      <button type="button" class="zoom-btn" data-zoom="0">Off</button>
      <button type="button" class="zoom-btn active" data-zoom="2">2.0×</button>
      <button type="button" class="zoom-btn" data-zoom="3">3.0×</button>
      <button type="button" class="zoom-btn" data-zoom="4.5">4.5×</button>
    </div>
  </div>
  <div class="loupe-stage" id="stage">
    <img id="leaf-img" alt="Leaf specimen preview" draggable="false" />
    <div class="loupe-lens" id="lens" aria-hidden="true"></div>
  </div>
</div>
"""

_LOUPE_CSS = """
.loupe-shell {
  font-family: var(--st-font, system-ui, sans-serif);
  color: var(--st-text-color);
  background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color);
  border-radius: var(--st-base-radius, 10px);
  padding: 0.75rem;
  box-sizing: border-box;
  user-select: none;
}

.loupe-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.65rem;
}

.loupe-meta {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
}

.loupe-title {
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--st-heading-color, var(--st-text-color));
}

.loupe-coords {
  font-family: var(--st-code-font, monospace);
  font-size: 0.75rem;
  opacity: 0.78;
}

.loupe-controls {
  display: inline-flex;
  gap: 0.3rem;
  background: var(--st-background-color);
  padding: 0.2rem;
  border-radius: var(--st-button-radius, 8px);
  border: 1px solid var(--st-border-color);
}

.zoom-btn {
  appearance: none;
  border: none;
  background: transparent;
  color: var(--st-text-color);
  font-family: var(--st-font, sans-serif);
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.28rem 0.55rem;
  border-radius: calc(var(--st-button-radius, 8px) - 3px);
  cursor: pointer;
  transition: background 120ms ease, color 120ms ease;
}

.zoom-btn:hover {
  background: var(--st-secondary-background-color);
}

.zoom-btn.active {
  background: var(--st-primary-color);
  color: #ffffff;
}

.loupe-stage {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: calc(var(--st-base-radius, 10px) - 2px);
  background: var(--st-background-color);
  border: 1px solid var(--st-border-color);
  touch-action: none;
  cursor: crosshair;
}

.loupe-stage img {
  display: block;
  width: 100%;
  max-height: 360px;
  object-fit: contain;
  margin: 0 auto;
}

.loupe-lens {
  position: absolute;
  width: 136px;
  height: 136px;
  border-radius: 50%;
  border: 2.5px solid var(--st-primary-color);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38), inset 0 0 0 1px rgba(255, 255, 255, 0.35);
  pointer-events: none;
  opacity: 0;
  transform: translate(-50%, -50%);
  transition: opacity 100ms ease;
  background-repeat: no-repeat;
}

.loupe-lens::after {
  content: "";
  position: absolute;
  left: 50%;
  top: 50%;
  width: 10px;
  height: 10px;
  border: 1.5px solid rgba(255, 255, 255, 0.85);
  border-radius: 50%;
  transform: translate(-50%, -50%);
}
"""

_LOUPE_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const stage = parentElement.querySelector("#stage");
  const img = parentElement.querySelector("#leaf-img");
  const lens = parentElement.querySelector("#lens");
  const coords = parentElement.querySelector("#coords");
  const buttons = parentElement.querySelectorAll(".zoom-btn");

  if (!stage || !img || !lens || !coords) return;

  let zoom = Number(stage.dataset.zoom || "2");
  let active = false;

  const nextSrc = (data && data.image_uri) || "";
  if (img.getAttribute("src") !== nextSrc && nextSrc) {
    img.setAttribute("src", nextSrc);
  }

  const updateButtonState = () => {
    buttons.forEach((btn) => {
      const z = Number(btn.getAttribute("data-zoom"));
      btn.classList.toggle("active", z === zoom);
    });
    stage.style.cursor = zoom === 0 ? "default" : "crosshair";
    if (zoom === 0) {
      lens.style.opacity = "0";
      coords.textContent = "Loupe disabled — pick a zoom level";
    } else if (!active) {
      coords.textContent = `Ready at ${zoom.toFixed(1)}× — hover or drag on leaf`;
    }
  };

  const moveLens = (clientX, clientY) => {
    if (zoom === 0 || !img.complete || img.naturalWidth === 0) return;

    const stageRect = stage.getBoundingClientRect();
    const imgRect = img.getBoundingClientRect();

    const naturalRatio = img.naturalWidth / img.naturalHeight;
    const boxRatio = imgRect.width / imgRect.height;

    let renderW = imgRect.width;
    let renderH = imgRect.height;
    let offsetX = imgRect.left - stageRect.left;
    let offsetY = imgRect.top - stageRect.top;

    if (naturalRatio > boxRatio) {
      renderH = imgRect.width / naturalRatio;
      offsetY += (imgRect.height - renderH) / 2;
    } else {
      renderW = imgRect.height * naturalRatio;
      offsetX += (imgRect.width - renderW) / 2;
    }

    const relX = clientX - stageRect.left - offsetX;
    const relY = clientY - stageRect.top - offsetY;

    if (relX < 0 || relY < 0 || relX > renderW || relY > renderH) {
      lens.style.opacity = "0";
      return;
    }

    const pctX = Math.max(0, Math.min(1, relX / renderW));
    const pctY = Math.max(0, Math.min(1, relY / renderH));

    const lensRadius = lens.offsetWidth / 2;
    const bgW = renderW * zoom;
    const bgH = renderH * zoom;
    const bgX = -(relX * zoom - lensRadius);
    const bgY = -(relY * zoom - lensRadius);

    lens.style.left = `${offsetX + relX}px`;
    lens.style.top = `${offsetY + relY}px`;
    lens.style.backgroundImage = `url("${img.src}")`;
    lens.style.backgroundSize = `${bgW}px ${bgH}px`;
    lens.style.backgroundPosition = `${bgX}px ${bgY}px`;
    lens.style.opacity = "1";

    coords.textContent = `Focus X: ${Math.round(pctX * 100)}% · Y: ${Math.round(pctY * 100)}% · ${zoom.toFixed(1)}×`;
  };

  const onPointerDown = (e) => {
    active = true;
    moveLens(e.clientX, e.clientY);
  };

  const onPointerMove = (e) => {
    if (e.pointerType === "mouse" || active) {
      moveLens(e.clientX, e.clientY);
    }
  };

  const onPointerUp = () => {
    active = false;
    if (zoom > 0) {
      lens.style.opacity = "0";
    }
  };

  const onLeave = () => {
    active = false;
    lens.style.opacity = "0";
    if (zoom > 0) {
      coords.textContent = `Ready at ${zoom.toFixed(1)}× — hover or drag on leaf`;
    }
  };

  const btnHandlers = [];
  buttons.forEach((btn) => {
    const handler = () => {
      zoom = Number(btn.getAttribute("data-zoom"));
      stage.dataset.zoom = String(zoom);
      updateButtonState();
    };
    btn.addEventListener("click", handler);
    btnHandlers.push([btn, handler]);
  });

  stage.addEventListener("pointerdown", onPointerDown);
  stage.addEventListener("pointermove", onPointerMove);
  stage.addEventListener("pointerup", onPointerUp);
  stage.addEventListener("pointercancel", onPointerUp);
  stage.addEventListener("pointerleave", onLeave);

  updateButtonState();

  return () => {
    stage.removeEventListener("pointerdown", onPointerDown);
    stage.removeEventListener("pointermove", onPointerMove);
    stage.removeEventListener("pointerup", onPointerUp);
    stage.removeEventListener("pointercancel", onPointerUp);
    stage.removeEventListener("pointerleave", onLeave);
    btnHandlers.forEach(([btn, handler]) => btn.removeEventListener("click", handler));
  };
}
"""


def _active_registry_key() -> int:
    try:
        from streamlit.components.v2.get_bidi_component_manager import (
            get_bidi_component_manager,
        )

        return id(get_bidi_component_manager())
    except Exception:  # noqa: BLE001
        return 0


@st.cache_resource(max_entries=8, show_spinner=False)
def _get_loupe_component(registry_id: int):
    # Keyed by active runtime registry ID so it registers once per Streamlit runtime
    # (and across isolated AppTest instances without module-reload issues).
    _ = registry_id
    return st.components.v2.component(
        "crophealth_leaf_loupe",
        html=_LOUPE_HTML,
        css=_LOUPE_CSS,
        js=_LOUPE_JS,
        isolate_styles=True,
    )


def render_leaf_loupe(image: Image.Image, *, key: str = "leaf_loupe") -> None:
    """Render an interactive zoom-loupe inspector for a PIL leaf image."""
    preview = image.convert("RGB").copy()
    preview.thumbnail((960, 960))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    component_fn = _get_loupe_component(_active_registry_key())
    component_fn(
        key=key,
        data={"image_uri": f"data:image/jpeg;base64,{encoded}"},
    )
