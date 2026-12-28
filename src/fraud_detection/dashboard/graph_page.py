"""Six bounded graph modes, with local interaction and explicit structural semantics."""

from __future__ import annotations

import streamlit as st

from fraud_detection.dashboard.client import APIClient
from fraud_detection.dashboard.common import page
from fraud_detection.dashboard.rendering import COLORS, legend_html, render_graph

MODES = {
    "Global Graph": "global",
    "Transaction Graph": "transaction",
    "Fraud Network": "fraud",
    "Entity Graph": "entity",
    "Community Graph": "community",
    "Temporal Graph": "temporal",
}


def _expand_node(node: dict) -> None:
    st.session_state.graph_mode = (
        "Transaction Graph" if node["type"] == "txn" else "Entity Graph"
    )
    if node["type"] == "txn":
        st.session_state.graph_transaction = str(node["transaction_id"])
    else:
        st.session_state.graph_entity_type = node["type"]
        st.session_state.graph_entity_key = node["entity_key"]
        st.session_state.graph_entity_index = ""


def content(api: APIClient) -> None:
    st.info(
        "Bounded views show shared attributes, not verified identities or fraud rings. "
        "Historical nodes are unscored. Use synthetic data for public demos."
    )
    counts = api.get("/dashboard/graph/statistics")
    first, second, third = st.columns(3)
    first.metric("Persisted nodes", f"{counts['nodes']:,}")
    second.metric("Logical relationships", f"{counts['relationships']:,}")
    third.metric("Typed architecture", "15 nodes / 14 logical relations")
    offset_range = counts.get("offset_range", [None, None])
    st.caption(
        f"Persisted raw TransactionDT range: {offset_range}. "
        "Initialization may be partial; verify the manual import before use."
    )
    with st.expander("Population by node / relationship type"):
        st.json(counts)
    mode_name = st.selectbox(
        "Graph mode",
        list(MODES),
        index=1 if "graph_seed" in st.session_state else 0,
        key="graph_mode",
    )
    mode = MODES[mode_name]
    with st.form("graph_controls"):
        left, right = st.columns(2)
        seed = left.text_input(
            "TransactionID · transaction/community modes",
            value=str(st.session_state.get("graph_seed", "")),
            key="graph_transaction",
        )
        kind = left.selectbox(
            "Typed entity namespace", list(COLORS)[1:], key="graph_entity_type"
        )
        entity = left.text_input(
            "Entity key · from graph node details", key="graph_entity_key"
        )
        entity_index = left.text_input(
            "Or Phase 6 typed training-node index", key="graph_entity_index"
        )
        types = left.multiselect(
            "Entity types", list(COLORS)[1:], default=list(COLORS)[1:]
        )
        probability = right.slider("Scored probability range", 0.0, 1.0, (0.0, 1.0))
        unscored = right.checkbox(
            "Include unscored historical transactions", value=True
        )
        minimum_time = right.text_input("Minimum raw TransactionDT")
        maximum_time = right.text_input("Maximum raw TransactionDT")
        hops = right.selectbox("Hop distance", [1, 2], index=1)
        node_limit = left.slider("Maximum rendered nodes", 5, 500, 150)
        edge_limit = left.slider("Maximum rendered edges", 10, 1500, 300)
        neighbors = right.slider("Transactions per shared attribute", 1, 50, 10)
        load = st.form_submit_button("Load graph", type="primary")
    if load:
        filters = {
            "mode": mode,
            "entity_type": kind,
            "entity_types": types,
            "hops": hops,
            "min_probability": probability[0],
            "max_probability": probability[1],
            "include_unscored": unscored,
            "node_limit": node_limit,
            "edge_limit": edge_limit,
            "neighbors_per_entity": neighbors,
        }
        if seed:
            filters["transaction_id"] = int(seed)
        if entity:
            filters["entity_key"] = entity
        if entity_index:
            filters["entity_index"] = int(entity_index)
        for name, text in (("min_offset", minimum_time), ("max_offset", maximum_time)):
            if text:
                filters[name] = int(text)
        st.session_state.graph_result = api.request(
            "POST", "/dashboard/graph", body=filters
        )
    if "graph_result" not in st.session_state:
        st.caption(
            "Choose a mode and load a bounded graph. "
            "The complete network is never rendered."
        )
        return
    data = st.session_state.graph_result
    st.caption(
        f"Loaded mode: {data['mode']} · {len(data['nodes'])} nodes · "
        f"{len(data['edges'])} edges · Entity degree: {data['entity_degree']}"
    )
    st.caption(
        "Red: E4 review recommended · Green: not recommended · Gray: unscored. "
        "This is a capped view, not a population estimate."
    )
    st.html(legend_html())
    st.iframe(render_graph(data), height=720)
    with st.expander("Typed legend and selected-node / expansion identifiers"):
        selection = (
            st.selectbox("Node details", [node["id"] for node in data["nodes"]])
            if data["nodes"]
            else None
        )
        if selection:
            node = next(node for node in data["nodes"] if node["id"] == selection)
            st.json(node)
            st.button(
                "Use selected node as expansion seed",
                on_click=_expand_node,
                args=(node,),
            )
            st.caption(
                "To expand, use this TransactionID in Transaction Graph or its typed "
                "entity key in Entity Graph, then adjust the bounded limits."
            )
    if "components" in data:
        st.caption(
            "Connected groups describe this bounded view only, "
            "not full-network communities or fraud rings."
        )
        st.json(data["components"])


def graph_page() -> None:
    page("Heterogeneous graph explorer", content)
