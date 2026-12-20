"""Offline Streamlit smoke tests; weather and inference are explicit requests."""
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from backend import weather
from frontend.components import api_client


def test_weather_and_baseline_without_scan_api():
    forecast = {
        "success": True, "location": "Jalandhar, Punjab, India",
        "temperature": 22.0, "humidity": 65.0, "rainfall": 3.0,
    }
    with patch.object(api_client, "_handle_request", side_effect=AssertionError("Unexpected scan API call")), \
            patch.object(weather, "fetch_weather", return_value=forecast) as fetch:
        at = AppTest.from_file(Path(__file__).resolve().parents[1] / "frontend/Home.py", default_timeout=8).run()
        assert not at.exception
        assert any(b.label == "Scan a leaf" for b in at.button)
        at.switch_page("app_pages/disease_detection.py").run()
        assert not at.exception
        at.switch_page("app_pages/risk_assessment.py").run()
        assert not at.exception
        fetch.assert_not_called()
        at.text_input(key="risk_location").set_value("Jalandhar, IN")
        next(b for b in at.button if b.label == "Get current weather").click().run()
        assert not at.exception
        fetch.assert_called_once_with("jalandhar, in")
        assert at.slider(key="risk_temp").value == 22.0
        assert at.slider(key="risk_humidity").value == 65.0
        assert at.slider(key="risk_rainfall").value == 3.0
        next(b for b in at.button if b.label == "Pin as baseline").click().run()
        assert not at.exception
        assert any(m.label == "Pinned baseline" for m in at.metric)
