"""Shared API lifecycle, feedback and presentation components."""

from __future__ import annotations

import os
from collections.abc import Callable

import streamlit as st

from fraud_detection.dashboard.client import APIClient, APIError, DashboardSettings


@st.cache_resource
def get_api() -> APIClient:
    return APIClient(DashboardSettings.from_env())


def page(title: str, content: Callable[[APIClient], None]) -> None:
    st.title(title)
    st.caption(
        "Synthetic demo · Handwritten rule · No E4 model loaded"
        if os.getenv("FRAUD_INFERENCE_MODE") == "synthetic"
        else "E4 · Experimental portfolio model · "
        "Not approved for financial decisioning"
    )
    try:
        with st.spinner("Loading verified backend data…"):
            content(get_api())
    except (APIError, ValueError) as exc:
        st.error(str(exc))
        st.caption("No fallback predictions or fabricated data are displayed.")
    except (KeyError, TypeError, IndexError):
        st.error("Backend response does not match the dashboard contract.")


def status(api: APIClient) -> dict:
    model = api.get("/model")
    ready = api.get("/ready")
    st.caption(
        f"API ready · PostgreSQL ready · {model['version']} · "
        f"{ready['graph_pending_batches']} graph batches pending"
    )
    return model
