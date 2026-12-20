"""
Thin HTTP client wrapper used by all Streamlit pages to talk to the
FastAPI backend. Every function fails gracefully (returns None / a status
tuple) rather than raising, so the UI can show a friendly message instead
of a stack trace if the backend is unreachable.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import requests
import streamlit as st


class _UncacheableBackendError(RuntimeError):
    """Raised internally so st.cache_data never caches transient offline errors."""


def _get_backend_url() -> str:
    """
    Resolve the backend URL in priority order:
    1. Streamlit secrets (Streamlit Community Cloud)
    2. BACKEND_URL environment variable
    3. localhost fallback for local development
    """
    try:
        url = st.secrets.get("BACKEND_URL", "")
        if url:
            return str(url).rstrip("/")
    except Exception:  # noqa: BLE001
        pass
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


BACKEND_URL = _get_backend_url()
TIMEOUT = (3.1, 12)
HEALTH_TIMEOUT = (2, 3)
PREDICT_TIMEOUT = (5, 95)


def _handle_request(method: str, path: str, *, timeout=TIMEOUT, **kwargs) -> tuple[bool, Any]:
    backend_url = _get_backend_url()
    url = f"{backend_url}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:  # noqa: BLE001
                detail = response.text
            return False, f"Backend error ({response.status_code}): {detail}"
        return True, response.json()
    except requests.exceptions.ConnectionError:
        return False, "The scan service is not responding. If it just woke up, wait a moment and retry."
    except requests.exceptions.Timeout:
        return False, "The service took too long to respond. If it is waking up, wait a moment and try again."
    except Exception as exc:  # noqa: BLE001
        return False, f"Unexpected error contacting backend: {exc}"


def check_health() -> Optional[dict]:
    ok, data = _handle_request("GET", "/health", timeout=HEALTH_TIMEOUT)
    return data if ok else None


@st.cache_data(ttl=20, show_spinner=False)
def _check_health_cached_impl() -> dict:
    ok, data = _handle_request("GET", "/health", timeout=HEALTH_TIMEOUT)
    if not ok or not isinstance(data, dict):
        raise _UncacheableBackendError(str(data))
    return data


def check_health_cached() -> Optional[dict]:
    """Return cached health dict when reachable, or None when offline."""
    try:
        return _check_health_cached_impl()
    except _UncacheableBackendError:
        return None


def predict_image(file_bytes: bytes, filename: str, content_type: str) -> tuple[bool, Any]:
    files = {"file": (filename, file_bytes, content_type)}
    return _handle_request("POST", "/predict", timeout=PREDICT_TIMEOUT, files=files)


def calculate_risk(payload: dict) -> tuple[bool, Any]:
    return _handle_request("POST", "/risk", json=payload)


def get_advisory(crop: str, condition: str) -> tuple[bool, Any]:
    return _handle_request("GET", f"/advisory/{crop}/{condition}")


@st.cache_data(ttl="10m", max_entries=64, show_spinner=False)
def _get_advisory_cached_impl(crop: str, condition: str) -> dict:
    ok, data = get_advisory(crop, condition)
    if not ok:
        raise _UncacheableBackendError(str(data))
    return data


def get_advisory_cached(crop: str, condition: str) -> tuple[bool, Any]:
    try:
        return True, _get_advisory_cached_impl(crop, condition)
    except _UncacheableBackendError as exc:
        return False, str(exc)


def list_advisory_conditions() -> tuple[bool, Any]:
    return _handle_request("GET", "/advisory-list")


@st.cache_data(ttl="10m", max_entries=4, show_spinner=False)
def _list_advisory_conditions_cached_impl() -> list[dict]:
    ok, data = list_advisory_conditions()
    if not ok:
        raise _UncacheableBackendError(str(data))
    return data


def list_advisory_conditions_cached() -> tuple[bool, Any]:
    try:
        return True, _list_advisory_conditions_cached_impl()
    except _UncacheableBackendError as exc:
        return False, str(exc)


def get_predictions(limit: int = 200) -> tuple[bool, Any]:
    return _handle_request("GET", "/predictions", params={"limit": limit})


@st.cache_data(ttl=30, max_entries=10, show_spinner=False)
def _get_predictions_cached_impl(limit: int = 200) -> list[dict]:
    ok, data = get_predictions(limit=limit)
    if not ok:
        raise _UncacheableBackendError(str(data))
    return data


def get_predictions_cached(limit: int = 200) -> tuple[bool, Any]:
    try:
        return True, _get_predictions_cached_impl(limit=limit)
    except _UncacheableBackendError as exc:
        return False, str(exc)


def save_prediction(payload: dict) -> tuple[bool, Any]:
    ok, data = _handle_request("POST", "/predictions", json=payload)
    if ok:
        clear_history_cache()
    return ok, data


def get_statistics() -> tuple[bool, Any]:
    return _handle_request("GET", "/statistics")


@st.cache_data(ttl=30, max_entries=4, show_spinner=False)
def _get_statistics_cached_impl() -> dict:
    ok, data = get_statistics()
    if not ok:
        raise _UncacheableBackendError(str(data))
    return data


def get_statistics_cached() -> tuple[bool, Any]:
    try:
        return True, _get_statistics_cached_impl()
    except _UncacheableBackendError as exc:
        return False, str(exc)


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def _live_weather(location: str) -> dict:
    from backend.weather import fetch_weather as get_city_weather

    data = get_city_weather(location)
    if not data.get("success"):
        raise ValueError(data["message"])
    return data


def fetch_weather(location: str) -> tuple[bool, Any]:
    try:
        return True, _live_weather(" ".join(location.casefold().split()))
    except ValueError as exc:
        return False, str(exc)


def clear_history_cache() -> None:
    _get_predictions_cached_impl.clear()
    _get_statistics_cached_impl.clear()


def clear_all_caches() -> None:
    _check_health_cached_impl.clear()
    _list_advisory_conditions_cached_impl.clear()
    _get_advisory_cached_impl.clear()
    clear_history_cache()


def backend_status_banner() -> bool:
    """Show a compact backend-connectivity warning if offline. Returns True if healthy."""
    health = check_health_cached()
    if health is None:
        st.error(
            f"Backend not reachable at `{_get_backend_url()}`. "
            f"Start it locally with `backend.bat` or "
            f"`uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000`.",
            icon=":material/cloud_off:",
        )
        return False
    return True
