"""Offline traffic simulation and signalized junction detection."""

from __future__ import annotations

import random
from typing import Any

from network import RoadNetwork

MAJOR_JUNCTION_HIGHWAYS = {
    "primary",
    "secondary",
    "trunk",
    "primary_link",
    "secondary_link",
}
MAJOR_CORRIDOR_HIGHWAYS = {"primary", "secondary", "trunk"}

# Piecewise-linear (hour, base_multiplier) control points over a 24-hour cycle.
_TIME_PROFILE_POINTS: list[tuple[float, float]] = [
    (0.0, 1.0),
    (5.0, 1.0),
    (7.0, 1.4),
    (9.0, 2.2),
    (12.0, 1.5),
    (15.0, 1.55),
    (18.0, 1.9),
    (21.0, 1.3),
    (23.0, 1.0),
    (24.0, 1.0),
]


def _has_traffic_signals_tag(value: Any) -> bool:
    """Return True if a node highway attribute represents or contains traffic_signals."""
    if value is None:
        return False
    if isinstance(value, str):
        return "traffic_signals" in value.lower()
    if isinstance(value, (list, tuple, set)):
        return any("traffic_signals" in str(item).lower() for item in value)
    return "traffic_signals" in str(value).lower()


def _edge_has_highway_in(value: Any, targets: set[str]) -> bool:
    """Return True if an edge highway attribute (string or list) matches any target tag."""
    if value is None:
        return False
    if isinstance(value, str):
        return value in targets
    if isinstance(value, (list, tuple, set)):
        return any(str(item) in targets for item in value)
    return str(value) in targets


def signal_junctions(network: RoadNetwork) -> set[Any]:
    """Return signalized junction nodes, falling back to major 3-way+ intersections."""
    G = network.G
    tagged = {
        node
        for node, data in G.nodes(data=True)
        if _has_traffic_signals_tag(data.get("highway"))
    }

    if len(tagged) >= 15:
        print(
            f"signal_junctions: used 'traffic_signals' node tag ({len(tagged)} junctions)"
        )
        network.signals = tagged
        return tagged

    fallback: set[Any] = set()
    for node in G.nodes():
        undirected_neighbors = (set(G.predecessors(node)) | set(G.successors(node))) - {
            node
        }
        if len(undirected_neighbors) < 3:
            continue

        has_major_edge = any(
            _edge_has_highway_in(data.get("highway"), MAJOR_JUNCTION_HIGHWAYS)
            for _, _, data in G.out_edges(node, data=True)
        ) or any(
            _edge_has_highway_in(data.get("highway"), MAJOR_JUNCTION_HIGHWAYS)
            for _, _, data in G.in_edges(node, data=True)
        )
        if has_major_edge:
            fallback.add(node)

    print(
        f"signal_junctions: found {len(tagged)} tagged (< 15), used fallback "
        f"major-road 3-way+ intersections ({len(fallback)} junctions)"
    )
    network.signals = fallback
    return fallback


def _signal_nodes(self: RoadNetwork) -> set[Any]:
    """Return and cache signalized junction nodes on self.signals."""
    cached = getattr(self, "signals", None)
    if cached is None:
        cached = signal_junctions(self)
        self.signals = cached
    return cached


RoadNetwork.signal_nodes = _signal_nodes


class TrafficSimulator:
    """Time-of-day traffic, incident spikes, and short-horizon congestion forecasting."""

    def __init__(self, network: RoadNetwork) -> None:
        """Bind simulator to a RoadNetwork instance."""
        self.network = network
        self._noise: dict[tuple[Any, Any], float] = {}
        self._spikes: dict[tuple[Any, Any], dict[str, float]] = {}

    def reset(self) -> None:
        """Clear dynamic congestion and forecasting state."""
        self.network.clear_congestion()
        self._noise.clear()
        self._spikes.clear()

    def time_profile(self, hour: float) -> float:
        """Return smooth piecewise-linear base congestion multiplier for hour in [0, 24)."""
        h = float(hour) % 24.0
        for (h0, m0), (h1, m1) in zip(
            _TIME_PROFILE_POINTS[:-1], _TIME_PROFILE_POINTS[1:]
        ):
            if h0 <= h <= h1:
                if h1 == h0:
                    return m0
                t = (h - h0) / (h1 - h0)
                return m0 + t * (m1 - m0)
        return 1.0

    def refresh(self, hour: float, seed: int = 42) -> None:
        """Deterministically populate road congestion for the given hour and random seed."""
        self.network.clear_congestion()
        self._noise.clear()
        self._spikes.clear()

        rng = random.Random(seed)
        base = self.time_profile(hour)

        seen_edges: set[tuple[Any, Any]] = set()
        for u, v in self.network.G.edges():
            if (u, v) in seen_edges:
                continue
            seen_edges.add((u, v))

            parallel_attrs = self.network.G[u][v].values()
            if any(
                _edge_has_highway_in(attr.get("highway"), MAJOR_CORRIDOR_HIGHWAYS)
                for attr in parallel_attrs
            ):
                noise = rng.uniform(0.9, 1.3)
                self._noise[(u, v)] = noise
                self.network.set_congestion(u, v, base * noise)
            elif any(
                _edge_has_highway_in(attr.get("highway"), {"residential"})
                for attr in parallel_attrs
            ):
                noise = rng.uniform(1.0, 1.1)
                self._noise[(u, v)] = noise
                self.network.set_congestion(u, v, noise)

    def spike(self, u: Any, v: Any, multiplier: float = 5.0) -> None:
        """Apply a congestion spike to directed edge (u, v)."""
        mult = float(multiplier)
        self._spikes[(u, v)] = {"multiplier": mult, "growth_per_min": 0.0}
        self.network.set_congestion(u, v, mult)

    def spike_corridor(
        self,
        path_nodes: list[Any],
        start_idx: int,
        length: int,
        multiplier: float = 6.0,
    ) -> list[tuple[Any, Any]]:
        """Spike `length` consecutive edges of `path_nodes` starting at `start_idx`."""
        start = max(0, start_idx)
        end = min(start + max(0, length), max(0, len(path_nodes) - 1))
        affected: list[tuple[Any, Any]] = []
        for idx in range(start, end):
            u, v = path_nodes[idx], path_nodes[idx + 1]
            self.spike(u, v, multiplier=multiplier)
            affected.append((u, v))
        return affected

    def add_growing_spike(
        self,
        u: Any,
        v: Any,
        start: float = 2.0,
        growth_per_min: float = 0.4,
    ) -> None:
        """Apply a linearly growing congestion spike on edge (u, v)."""
        start_val = float(start)
        self._spikes[(u, v)] = {
            "multiplier": start_val,
            "growth_per_min": float(growth_per_min),
        }
        self.network.set_congestion(u, v, start_val)

    def tick(self, minutes_elapsed: float) -> None:
        """Update network congestion for each active growing spike at minutes_elapsed."""
        elapsed = float(minutes_elapsed)
        for (u, v), spike_info in self._spikes.items():
            growth = spike_info["growth_per_min"]
            if growth > 0.0:
                current = min(8.0, spike_info["multiplier"] + growth * elapsed)
                self.network.set_congestion(u, v, current)

    def forecast(
        self,
        u: Any,
        v: Any,
        minutes_ahead: float,
        hour: float,
    ) -> float:
        """Predict congestion multiplier for (u, v) `minutes_ahead` from `hour`."""
        future_base = self.time_profile(float(hour) + float(minutes_ahead) / 60.0)
        noise = self._noise.get((u, v), 1.0)
        predicted = future_base * noise

        spike_info = self._spikes.get((u, v))
        if spike_info is not None and spike_info["growth_per_min"] > 0.0:
            spike_val = min(
                8.0,
                spike_info["multiplier"]
                + spike_info["growth_per_min"] * float(minutes_ahead),
            )
            predicted += spike_val

        return predicted
