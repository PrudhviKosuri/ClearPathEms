"""Build and save a directed drivable road network graph for Vijayawada."""

from __future__ import annotations

from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import osmnx as ox

CENTER = (16.50565, 80.64855)  # Benz Circle, Vijayawada (lat, lon)
DIST_M = 3500
OUT_PATH = "data/vijayawada.graphml"


def _get_routing_func(name: str) -> Callable[..., Any]:
    """Return an OSMnx routing function, supporting both 2.x (ox.routing) and 1.x (top-level)."""
    try:
        return getattr(ox.routing, name)
    except AttributeError:
        return getattr(ox, name)


def add_speeds_and_travel_times(G: Any, fallback_kph: float = 30) -> Any:
    """Populate edge speed_kph and travel_time attributes while preserving graph directionality."""
    add_edge_speeds = _get_routing_func("add_edge_speeds")
    add_edge_travel_times = _get_routing_func("add_edge_travel_times")
    G = add_edge_speeds(G, fallback=fallback_kph)
    G = add_edge_travel_times(G)
    return G


def _is_oneway(value: Any) -> bool:
    """Return True if an edge's oneway attribute indicates a one-way road."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    if isinstance(value, (list, tuple, set)):
        return any(_is_oneway(item) for item in value)
    return bool(value)


def _min_mean_max(values: list[float]) -> tuple[float, float, float]:
    """Return (min, mean, max) for a non-empty list of floats."""
    if not values:
        return (0.0, 0.0, 0.0)
    return (min(values), statistics.fmean(values), max(values))


def print_summary(G: Any) -> None:
    """Print summary statistics for the road network graph."""
    node_count = G.number_of_nodes()
    edge_count = G.number_of_edges()

    oneway_count = 0
    total_length_m = 0.0
    speeds: list[float] = []
    travel_times: list[float] = []

    for _, _, data in G.edges(data=True):
        if _is_oneway(data.get("oneway")):
            oneway_count += 1
        total_length_m += float(data.get("length", 0.0))
        if "speed_kph" in data:
            speeds.append(float(data["speed_kph"]))
        if "travel_time" in data:
            travel_times.append(float(data["travel_time"]))

    total_length_km = total_length_m / 1000.0
    speed_min, speed_mean, speed_max = _min_mean_max(speeds)
    tt_min, tt_mean, tt_max = _min_mean_max(travel_times)

    print(f"Nodes: {node_count}")
    print(f"Edges: {edge_count}")
    print(f"One-way edges: {oneway_count}")
    print(f"Total drivable length: {total_length_km:.2f} km")
    print(
        f"speed_kph (min / mean / max): "
        f"{speed_min:.2f} / {speed_mean:.2f} / {speed_max:.2f}"
    )
    print(
        f"travel_time s (min / mean / max): "
        f"{tt_min:.2f} / {tt_mean:.2f} / {tt_max:.2f}"
    )


def main() -> None:
    """Download the Vijayawada road network, enrich it, save GraphML, and print a summary."""
    print(f"Downloading drivable road network around {CENTER} (dist={DIST_M} m)...")
    try:
        G = ox.graph_from_point(
            CENTER,
            dist=DIST_M,
            network_type="drive",
            simplify=True,
        )
    except Exception as exc:
        print(
            f"Failed to download road network ({exc}). "
            "Please check your internet connection and try again."
        )
        sys.exit(1)

    G = add_speeds_and_travel_times(G, fallback_kph=30)

    out_path = Path(OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, OUT_PATH)
    print(f"Saved directed graph to {OUT_PATH}")

    print_summary(G)


if __name__ == "__main__":
    main()
