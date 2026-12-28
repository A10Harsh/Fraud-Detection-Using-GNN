"""Server-filtered transaction and dedicated review queues."""

from __future__ import annotations

import streamlit as st

from fraud_detection.dashboard.client import APIClient
from fraud_detection.dashboard.common import page


def explorer(api: APIClient, alerts_only: bool = False) -> None:
    prefix = "alerts" if alerts_only else "transactions"
    with st.form(prefix + "_filters"):
        first, second, third = st.columns(3)
        identifier = first.text_input("TransactionID (optional)")
        minimum_amount = first.number_input("Minimum amount", min_value=0.0)
        maximum_amount = first.text_input("Maximum amount (optional)")
        minimum_probability, maximum_probability = second.slider(
            "Probability range", 0.0, 1.0, (0.0, 1.0)
        )
        recommendation = second.selectbox(
            "Review recommendation",
            ["Flagged"] if alerts_only else ["All", "Flagged", "Not flagged"],
        )
        minimum_time = second.text_input("Minimum raw TransactionDT (optional)")
        maximum_time = second.text_input("Maximum raw TransactionDT (optional)")
        sort = third.selectbox(
            "Sort by", ["offset", "transaction_id", "amount", "probability"]
        )
        descending = third.checkbox("Descending", value=True)
        limit = third.selectbox("Rows per page", [10, 25, 50, 100], index=1)
        page_number = third.number_input(
            "Page (zero based)", min_value=0, max_value=10000, step=1
        )
        st.form_submit_button("Apply filters", type="primary")
    filters = {
        "min_amount": minimum_amount,
        "min_probability": minimum_probability,
        "max_probability": maximum_probability,
        "sort": sort,
        "descending": descending,
        "limit": limit,
        "page": page_number,
    }
    for key, text, converter in (
        ("transaction_id", identifier, int),
        ("max_amount", maximum_amount, float),
        ("min_offset", minimum_time, int),
        ("max_offset", maximum_time, int),
    ):
        if text:
            filters[key] = converter(text)
    if recommendation != "All":
        filters["review"] = recommendation == "Flagged"
    result = api.get("/dashboard/transactions", filters)
    st.caption(
        f"{result['total']:,} matching transactions · Page {result['page']} · "
        f"More pages: {result['has_next']}"
    )
    st.dataframe(
        [
            {key: value for key, value in row.items() if key != "payload"}
            for row in result["items"]
        ],
        width="stretch",
    )
    if not result["items"]:
        st.info(
            "No scored operational transactions match. "
            "Historical graph nodes are unscored and explored separately."
        )
        return
    selected = st.selectbox(
        "Inspect transaction",
        [row["TransactionID"] for row in result["items"]],
        key=prefix + "_selected",
    )
    transaction = next(
        row for row in result["items"] if row["TransactionID"] == selected
    )
    st.json(transaction)
    if not transaction["graph_synchronized"]:
        st.info(
            "Prediction is persisted; graph synchronization is pending. "
            "Refresh after outbox delivery."
        )
    if st.button("Open graph neighborhood", key=prefix + "_graph"):
        st.session_state.graph_seed = selected
        st.session_state.graph_mode = "Transaction Graph"
        st.session_state.graph_transaction = str(selected)
        st.switch_page(st.session_state.graph_page)


def transaction_page() -> None:
    page("Transaction explorer", explorer)


def alerts_page() -> None:
    page("Review queue", lambda api: explorer(api, True))
