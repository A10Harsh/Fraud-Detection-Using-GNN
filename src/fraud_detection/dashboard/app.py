"""Run with streamlit run; pages communicate exclusively through the backend API."""

from __future__ import annotations

import os

import streamlit as st

from fraud_detection.dashboard.graph_page import graph_page
from fraud_detection.dashboard.overview import overview_page
from fraud_detection.dashboard.predictions import prediction_page
from fraud_detection.dashboard.transactions import alerts_page, transaction_page

st.set_page_config(
    page_title=(
        "Fraud Intelligence · Synthetic demo"
        if os.getenv("FRAUD_INFERENCE_MODE") == "synthetic"
        else "Fraud Intelligence · E4"
    ),
    page_icon=":material/hub:",
    layout="wide",
)
st.session_state.graph_page = st.Page(
    graph_page, title="Graph Explorer", icon=":material/hub:"
)
navigation = st.navigation(
    [
        st.Page(overview_page, title="Overview", icon=":material/dashboard:"),
        st.session_state.graph_page,
        st.Page(
            prediction_page, title="Fraud Prediction", icon=":material/add_circle:"
        ),
        st.Page(transaction_page, title="Transactions", icon=":material/table_rows:"),
        st.Page(alerts_page, title="Review Queue", icon=":material/flag:"),
    ]
)
st.sidebar.caption(
    "Synthetic demo only. No model performance claims."
    if os.getenv("FRAUD_INFERENCE_MODE") == "synthetic"
    else "Experimental portfolio system. No production approval. "
    "Local/private data only."
)
if st.sidebar.button("Refresh backend data"):
    st.rerun()
navigation.run()
