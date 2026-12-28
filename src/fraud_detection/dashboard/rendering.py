"""Bounded PyVis HTML with escaped labels and text-only selected-node details."""

from __future__ import annotations

import html
import json

from pyvis.network import Network

COLORS = {
    "txn": "#94a3b8",
    "card1": "#38bdf8",
    "card2": "#0ea5e9",
    "card3": "#0284c7",
    "card4": "#7dd3fc",
    "card5": "#0369a1",
    "card6": "#075985",
    "addr1": "#a78bfa",
    "addr2": "#8b5cf6",
    "p_email": "#fbbf24",
    "r_email": "#f59e0b",
    "device": "#2dd4bf",
    "devtype": "#14b8a6",
    "os": "#fb923c",
    "browser": "#f97316",
}
SHAPES = {
    kind: (
        "dot"
        if kind == "txn"
        else "diamond"
        if kind.startswith("card")
        else "square"
        if kind.startswith("addr")
        else "triangle"
        if "email" in kind
        else "hexagon"
        if kind in {"device", "devtype"}
        else "star"
    )
    for kind in COLORS
}


def render_graph(data: dict) -> str:
    """Escape source text and independently bound the renderer."""
    if len(data["nodes"]) > 500 or len(data["edges"]) > 1500:
        raise ValueError("Graph exceeds rendering limits")
    network = Network(
        height="620px",
        width="100%",
        directed=True,
        bgcolor="#101827",
        font_color="#e2e8f0",
        cdn_resources="in_line",
    )
    ids = {node["id"] for node in data["nodes"]}
    for node in data["nodes"]:
        kind = node["type"]
        if kind not in COLORS:
            raise ValueError("Unknown graph node type")
        review = node.get("review")
        color = COLORS[kind]
        if kind == "txn" and review is not None:
            color = "#fb7185" if review is True else "#34d399"
        label = str(node.get("transaction_id", node.get("entity_key", node["id"])))
        title = html.escape(json.dumps(node, sort_keys=True, ensure_ascii=True))
        network.add_node(
            html.escape(node["id"]),
            label=html.escape(label[:28]),
            title=title,
            color=color,
            shape=SHAPES[kind],
            group=kind,
        )
    for edge in data["edges"]:
        if edge["source"] not in ids or edge["target"] not in ids:
            raise ValueError("Graph edge has an absent endpoint")
        network.add_edge(
            html.escape(edge["source"]),
            html.escape(edge["target"]),
            label=html.escape(edge["relation"]),
            arrows="to",
        )
    network.set_options(
        json.dumps(
            {
                "physics": {"stabilization": {"iterations": 100}},
                "interaction": {
                    "hover": True,
                    "navigationButtons": True,
                    "keyboard": True,
                },
                "edges": {"color": "#475569", "font": {"size": 9, "color": "#94a3b8"}},
            }
        )
    )
    document = network.generate_html()
    details = """<pre id="selection" style="color:#cbd5e1;white-space:pre-wrap"></pre>
<script>network.on('click', function(event) {
  var selected=event.nodes.length ? nodes.get(event.nodes[0]) : null;
  document.getElementById('selection').textContent=selected ?
    'Selected '+selected.id+' | '+selected.group+' | '+selected.label : 'Select a node';
});</script>"""
    return document.replace("</body>", details + "</body>")


def legend_html() -> str:
    """Static trusted type/color legend; transaction decisions have separate colors."""
    return " ".join(
        f'<span style="display:inline-block;margin:4px;padding:4px 8px;'
        f'border-left:4px solid {color};color:#e2e8f0">{kind}</span>'
        for kind, color in COLORS.items()
    )
