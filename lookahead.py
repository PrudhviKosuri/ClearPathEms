"""Predictive lookahead scanner for proactive congestion avoidance."""

from __future__ import annotations

from typing import Any

import networkx as nx

from network import RoadNetwork
from traffic import TrafficSimulator


class Lookahead:
    """Scan upcoming route edges for forecasted congestion spikes and find detours."""

    def __init__(
        self,
        network: RoadNetwork,
        traffic: TrafficSimulator,
        horizon_min: float = 15.0,
        threshold: float = 3.0,
        min_gain_s: float = 20.0,
    ) -> None:
        self.network = network
        self.traffic = traffic
        self.horizon_min = float(horizon_min)
        self.threshold = float(threshold)
        self.min_gain_s = float(min_gain_s)
        self.last_scan: dict[str, Any] | None = None

    def scan(
        self,
        route: dict[str, Any] | None,
        edge_idx: int,
        hour: float,
        sim_minutes: float,
    ) -> dict[str, Any] | None:
        """Scan upcoming edges up to horizon_min; return alternative route if worth rerouting."""
        self.last_scan = None
        if not route:
            return None
        edges = route.get("edges", [])
        if not edges or edge_idx >= len(edges) - 1:
            return None

        edge_times = [
            float(self.network._edge_cost(u, v)) for u, v in edges
        ]
        upcoming = edges[edge_idx + 1 :]
        next_node = edges[edge_idx][1]
        dest_node = route["nodes"][-1]

        current_hour = float(hour) + float(sim_minutes) / 60.0
        cum_s = edge_times[edge_idx]

        bottleneck_edges: list[tuple[Any, Any]] = []
        forecasts: dict[tuple[Any, Any], float] = {}
        lead_min: float | None = None

        for rel_idx, (u, v) in enumerate(upcoming):
            offset_min = cum_s / 60.0
            cum_s += edge_times[edge_idx + 1 + rel_idx]
            if offset_min > self.horizon_min:
                break

            predicted = self.traffic.forecast(u, v, offset_min, current_hour)
            if predicted >= self.threshold:
                bottleneck_edges.append((u, v))
                forecasts[(u, v)] = predicted
                if lead_min is None:
                    lead_min = offset_min

        if not bottleneck_edges or lead_min is None:
            return None

        saved_congestion = dict(self.network.congestion)
        try:
            for (u, v), pred in forecasts.items():
                self.network.set_congestion(u, v, pred)

            stay_eta_s = sum(
                float(self.network._edge_cost(u, v)) for u, v in upcoming
            )
            try:
                alt_route = self.network.route(next_node, dest_node)
            except nx.NetworkXNoPath:
                return None
        finally:
            self.network.congestion.clear()
            self.network.congestion.update(saved_congestion)

        alt_eta_s = float(alt_route["eta_s"])
        acted = alt_eta_s + self.min_gain_s < stay_eta_s
        result = {
            "bottleneck_edges": bottleneck_edges,
            "lead_min": lead_min,
            "stay_eta_s": stay_eta_s,
            "alt_eta_s": alt_eta_s,
            "alt_route": alt_route,
        }
        self.last_scan = {**result, "acted": acted}
        if acted:
            return result
        return None
