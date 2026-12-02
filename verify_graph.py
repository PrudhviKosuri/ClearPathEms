"""Verify the saved Vijayawada road network graph offline."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import networkx as nx
import osmnx as ox

GRAPH_PATH = "data/vijayawada.graphml"
ORIGIN = ("Origin (Benz Circle)", 16.50565, 80.64855)
DESTINATION = ("Destination (Government General Hospital)", 16.5130963, 80.6187886)
SNAP_WARN_THRESHOLD_M = 300.0


def snap_to_nearest_node(
    G: nx.MultiDiGraph, label: str, lat: float, lon: float
) -> int:
    """Snap a (lat, lon) point to its nearest graph node and warn if > 300 m away."""
    node = ox.distance.nearest_nodes(G, X=lon, Y=lat)
    node_data = G.nodes[node]
    dist_m = float(
        ox.distance.great_circle(lat, lon, float(node_data["y"]), float(node_data["x"]))
    )
    print(f"{label}: nearest node {node} (distance: {dist_m:.1f} m)")
    if dist_m > SNAP_WARN_THRESHOLD_M:
        print(
            f"WARNING: {label} is {dist_m:.1f} m from its nearest node "
            f"(exceeds {SNAP_WARN_THRESHOLD_M:.0f} m). "
            "The point may lie outside the downloaded area; consider a larger DIST_M."
        )
    return node


def compute_route_metrics(
    G: nx.MultiDiGraph, route: list[Any]
) -> tuple[float, float]:
    """Sum minimum-weight parallel edge travel_time (s) and length (m) along a route."""
    total_time_s = 0.0
    total_length_m = 0.0

    for u, v in zip(route[:-1], route[1:]):
        parallel_edges = G.get_edge_data(u, v)
        best_edge = min(
            parallel_edges.values(),
            key=lambda data: float(data.get("travel_time", float("inf"))),
        )
        total_time_s += float(best_edge["travel_time"])
        total_length_m += float(best_edge.get("length", 0.0))

    return total_time_s, total_length_m


def node_coords(G: nx.MultiDiGraph, node: Any) -> tuple[float, float]:
    """Return (lat, lon) coordinates for a graph node."""
    data = G.nodes[node]
    return (float(data["y"]), float(data["x"]))


def main() -> None:
    """Load the saved GraphML file and verify routing between Origin and Destination."""
    graph_file = Path(GRAPH_PATH)
    if not graph_file.exists():
        print(f"Graph file not found: {GRAPH_PATH}. Run build_graph.py first.")
        sys.exit(1)

    G = ox.load_graphml(GRAPH_PATH)
    is_multidigraph = isinstance(G, nx.MultiDiGraph)
    print(f"Loaded {GRAPH_PATH}")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"Graph type: {type(G).__name__} (MultiDiGraph={is_multidigraph})")
    if not is_multidigraph:
        print("ERROR: Expected a directed MultiDiGraph.")
        sys.exit(1)

    o = snap_to_nearest_node(G, *ORIGIN)
    d = snap_to_nearest_node(G, *DESTINATION)

    try:
        route = nx.shortest_path(G, o, d, weight="travel_time")
    except nx.NetworkXNoPath:
        print(
            "No drivable path found between origin and destination. "
            "The destination may be outside the downloaded area — try increasing DIST_M "
            "in build_graph.py and rebuilding the graph."
        )
        sys.exit(1)

    total_time_s, total_length_m = compute_route_metrics(G, route)
    hops = len(route) - 1
    first_three = [node_coords(G, n) for n in route[:3]]
    last_three = [node_coords(G, n) for n in route[-3:]]

    print(f"Hops: {hops}")
    print(f"Route time: {total_time_s / 60.0:.1f} min ({total_time_s:.1f} s)")
    print(f"Route length: {total_length_m / 1000.0:.2f} km ({total_length_m:.1f} m)")
    print(f"First 3 node coordinates (lat, lon): {first_three}")
    print(f"Last 3 node coordinates (lat, lon): {last_three}")


if __name__ == "__main__":
    main()
