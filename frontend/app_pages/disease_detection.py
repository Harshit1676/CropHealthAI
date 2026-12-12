"""CropHealth AI — Disease Detection page."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from frontend.components.detection_workbench import render_detection_workbench

render_detection_workbench(mode="disease")
