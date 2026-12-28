"""Live application summary with probability/review terminology."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from fraud_detection.dashboard.client import APIClient
from fraud_detection.dashboard.common import page, status


def content(api: APIClient) -> None:
    status(api)
    data = api.get("/dashboard/overview")
    first = st.columns(3)
    first[0].metric("Scored transactions", f"{data['transactions']:,}")
    first[1].metric(
        "Transaction amount · dataset units", f"{data['total_amount']:,.2f}"
    )
    first[2].metric("Flagged for review", f"{data['flagged_transactions']:,}")
    second = st.columns(3)
    second[0].metric("Flagged amount · dataset units", f"{data['flagged_amount']:,.2f}")
    second[1].metric("Review rate", f"{data['review_rate']:.2%}")
    second[2].metric(
        "Mean calibrated probability",
        "—"
        if data["average_probability"] is None
        else f"{data['average_probability']:.3f}",
    )
    st.info(
        "Recommendations are predictions, not confirmed fraud. "
        "Flagged amounts are not prevented financial losses."
    )
    trends = data["trends"]
    figure = go.Figure()
    for name, label in (
        ("transactions", "Transaction volume"),
        ("review_recommendations", "Review recommendations"),
    ):
        figure.add_scatter(
            x=[row["offset"] for row in trends],
            y=[row[name] for row in trends],
            name=label,
            mode="lines+markers",
        )
    figure.update_layout(
        template="plotly_dark",
        xaxis_title="Raw TransactionDT bin start",
        yaxis_title="Transactions",
    )
    st.plotly_chart(figure, width="stretch")
    histogram = data["distribution"]
    figure = go.Figure(
        go.Bar(
            x=[row["probability"] for row in histogram],
            y=[row["transactions"] for row in histogram],
            width=0.045,
        )
    )
    figure.update_layout(
        template="plotly_dark",
        title="Live calibrated probability distribution",
        xaxis_title="Calibrated probability bin",
        yaxis_title="Transactions",
    )
    st.plotly_chart(figure, width="stretch")
    st.subheader("Recent review recommendations")
    recent = api.get(
        "/dashboard/transactions", {"review": True, "sort": "offset", "limit": 10}
    )
    st.dataframe(
        [
            {key: value for key, value in row.items() if key != "payload"}
            for row in recent["items"]
        ],
        width="stretch",
    )
    st.caption(
        "Live statistics cover scored operational transactions only. "
        "Raw offsets have no asserted calendar date."
    )


def overview_page() -> None:
    page("Fraud intelligence", content)
