"""Single and CSV prediction workflows, using the actual backend serving contract."""

from __future__ import annotations

import streamlit as st

from fraud_detection.dashboard.client import APIClient
from fraud_detection.dashboard.common import page, status
from fraud_detection.dashboard.inputs import (
    convert_value,
    csv_bytes,
    field_type,
    parse_csv,
)


def _result(response: dict, threshold: float) -> None:
    st.subheader("Last successfully persisted predictions")
    rows = [
        {key: value for key, value in row.items() if key != "entity_status"}
        for row in response["predictions"]
    ]
    st.caption(f"Frozen calibrated review threshold: {threshold:.17g}")
    st.dataframe(rows, width="stretch")
    st.download_button(
        "Download prediction results",
        csv_bytes(rows),
        file_name="e4_predictions.csv",
        mime="text/csv",
    )
    with st.expander("Known, missing and unseen entity handling"):
        st.json([row["entity_status"] for row in response["predictions"]])


def content(api: APIClient) -> None:
    status(api)
    if "input_contract" not in st.session_state:
        st.session_state.input_contract = api.get("/dashboard/contract")
    if st.button("Load next synthetic example"):
        st.session_state.input_contract = api.get("/dashboard/contract")
        st.session_state.input_generation = (
            st.session_state.get("input_generation", 0) + 1
        )
    contract = st.session_state.input_contract
    st.warning(
        "Submit complete timestamp groups after committed history. Late or "
        "separately submitted tied rows receive HTTP 409. "
        "Identical retries reuse their deterministic idempotency key."
    )
    st.caption(
        f"Example history boundary: {contract['history_offset']}. "
        "Refresh the example after successful scoring."
    )
    st.download_button(
        "Download valid synthetic CSV",
        csv_bytes([contract["example"]]),
        file_name="synthetic_transactions.csv",
        mime="text/csv",
    )
    single, batch = st.tabs(["Single transaction", "Batch CSV"])
    with single:
        values = {}
        with st.form("single_prediction"):
            columns = st.columns(3)
            for index, (name, specification) in enumerate(
                contract["schema"]["properties"].items()
            ):
                with columns[index % 3]:
                    value = contract["example"][name]
                    key = f"input_{st.session_state.get('input_generation', 0)}_{name}"
                    if field_type(specification) == "boolean":
                        values[name] = st.checkbox(name, value=bool(value), key=key)
                    else:
                        values[name] = st.text_input(
                            name, value="" if value is None else str(value), key=key
                        )
            complete = st.checkbox(
                "This is the complete timestamp group (one transaction)"
            )
            submitted = st.form_submit_button("Score transaction", type="primary")
        if submitted:
            if not complete:
                st.error("Confirm timestamp completeness before scoring.")
            else:
                row = {
                    name: value
                    if isinstance(value, bool)
                    else convert_value(value, contract["schema"]["properties"][name])
                    for name, value in values.items()
                }
                validated = api.request(
                    "POST",
                    "/dashboard/validate",
                    body={"transactions": [row], "timestamps_complete": True},
                )
                st.session_state.last_prediction = api.score(validated["transactions"])
    with batch:
        uploaded = st.file_uploader(
            "CSV · exact serving columns · no labels", type=["csv"]
        )
        complete = st.checkbox(
            "CSV contains complete chronological timestamp groups", key="csv_complete"
        )
        if uploaded is not None:
            rows = parse_csv(uploaded.getvalue(), contract)
            st.caption(
                f"{len(rows)} rows parsed. Backend validation runs before any scoring."
            )
            st.dataframe(rows[:5], width="stretch")
            if st.button("Validate and score CSV", type="primary"):
                if not complete:
                    st.error("Confirm timestamp completeness before scoring.")
                else:
                    validated = api.request(
                        "POST",
                        "/dashboard/validate",
                        body={"transactions": rows, "timestamps_complete": True},
                    )
                    st.session_state.last_prediction = api.score(
                        validated["transactions"]
                    )
    if "last_prediction" in st.session_state:
        _result(st.session_state.last_prediction, contract["threshold"])


def prediction_page() -> None:
    page("Fraud prediction", content)
