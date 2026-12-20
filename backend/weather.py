"""Keyless city-level weather for the educational demo."""
from __future__ import annotations

from datetime import datetime, timedelta
from math import isfinite
import json
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 6
ATTRIBUTION_URL = "https://open-meteo.com/"


def is_weather_api_configured() -> bool:
    return True


def _unavailable(message: str) -> dict:
    return {"success": False, "source": "unavailable", "message": message}


def _read(url: str, params: dict) -> dict:
    with urlopen(f"{url}?{urlencode(params, quote_via=quote)}", timeout=TIMEOUT) as response:
        data = json.load(response)
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError("invalid weather response")
    return data


def _number(value: object, minimum: float, maximum: float = float("inf")) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("weather value missing")
    if not isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("weather value out of bounds")
    return float(value)


def _rain_last_24h(hourly: dict, current_time: str) -> float:
    # Open-Meteo rain and showers refer to the preceding hour; timestamps are UTC.
    end = datetime.fromisoformat(current_time).replace(minute=0, second=0, microsecond=0)
    times, rain, showers = hourly["time"], hourly["rain"], hourly["showers"]
    if not len(times) == len(rain) == len(showers):
        raise ValueError("misaligned hourly weather data")
    rows = {time: (r, s) for time, r, s in zip(times, rain, showers)}
    total = 0.0
    for offset in range(24):
        stamp = (end - timedelta(hours=offset)).isoformat(timespec="minutes")
        r, s = rows[stamp]
        total += _number(r, 0) + _number(s, 0)
    return round(total, 1)


def fetch_weather(location: str) -> dict:
    location = " ".join(location.split())
    if not 2 <= len(location) <= 100:
        return _unavailable("Enter a city or town name (2–100 characters).")
    try:
        # Also accept a two-letter country hint, e.g. "Jalandhar, IN".
        raw_name, sep, raw_hint = location.partition(",")
        hint = raw_hint.strip()
        params = {"name": raw_name.strip(), "count": 10, "language": "en"}
        if sep and len(hint) == 2 and hint.isascii() and hint.isalpha():
            params["countryCode"] = hint.upper()
        lookup = _read(GEOCODING_URL, params)
        candidates = lookup.get("results") or []
        if sep and "countryCode" not in params:
            candidates = [
                p for p in candidates if hint and any(
                    hint.casefold() in str(p.get(key, "")).casefold()
                    for key in ("admin1", "country")
                )
            ]
        if not candidates:
            return _unavailable("No matching location. Try a city name or add a two-letter country code.")
        place = candidates[0]
        data = _read(FORECAST_URL, {
            "latitude": _number(place["latitude"], -90, 90),
            "longitude": _number(place["longitude"], -180, 180),
            "current": "temperature_2m,relative_humidity_2m",
            "hourly": "rain,showers", "past_hours": 24, "forecast_hours": 1, "timezone": "GMT",
        })
        current = data["current"]
        label = ", ".join(dict.fromkeys(
            p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
        ))
        return {
            "success": True, "source": "api", "location": label or location,
            "temperature": _number(current["temperature_2m"], -100, 70),
            "humidity": _number(current["relative_humidity_2m"], 0, 100),
            "rainfall": _rain_last_24h(data["hourly"], current["time"]),
            "description": "Open-Meteo model estimate; rainfall covers the last 24 completed hours.",
        }
    except (URLError, TimeoutError, OSError, KeyError, ValueError, TypeError, AttributeError):
        return _unavailable("Live weather is unavailable right now. Try again or enter values manually.")
