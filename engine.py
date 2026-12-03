"""Dispatch, movement, alert, rerouting, and SQLite journal engine."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import sqlite3
from typing import Any
import uuid

import networkx as nx

from hospitals import rank_hospitals, set_beds
from lookahead import Lookahead
from network import RoadNetwork
from traffic import TrafficSimulator, signal_junctions


def _json_node(node: Any) -> int | str:
    """Convert a graph node identifier to a plain JSON-serializable int or str."""
    if isinstance(node, bool):
        return str(node)
    if isinstance(node, int):
        return int(node)
    try:
        return int(node)
    except (TypeError, ValueError):
        return str(node)


def _interpolate_polyline(
    points: list[list[float]], frac: float
) -> tuple[float, float]:
    """Interpolate (lat, lon) along a polyline at normalized fraction frac in [0, 1]."""
    if not points:
        raise ValueError("Cannot interpolate empty polyline")
    if len(points) == 1 or frac <= 0.0:
        return (float(points[0][0]), float(points[0][1]))
    if frac >= 1.0:
        return (float(points[-1][0]), float(points[-1][1]))

    cos_lat = math.cos(math.radians(points[0][0]))
    seg_lengths: list[float] = []
    total_len = 0.0
    for (lat0, lon0), (lat1, lon1) in zip(points[:-1], points[1:]):
        seg_len = math.hypot(lat1 - lat0, (lon1 - lon0) * cos_lat)
        seg_lengths.append(seg_len)
        total_len += seg_len

    if total_len <= 0.0:
        return (float(points[-1][0]), float(points[-1][1]))

    target = frac * total_len
    covered = 0.0
    for idx, seg_len in enumerate(seg_lengths):
        if covered + seg_len >= target or idx == len(seg_lengths) - 1:
            local_frac = 0.0 if seg_len <= 0.0 else (target - covered) / seg_len
            local_frac = max(0.0, min(1.0, local_frac))
            lat0, lon0 = points[idx]
            lat1, lon1 = points[idx + 1]
            return (
                float(lat0 + local_frac * (lat1 - lat0)),
                float(lon0 + local_frac * (lon1 - lon0)),
            )
        covered += seg_len

    return (float(points[-1][0]), float(points[-1][1]))


class Engine:
    """Simulation engine for ambulance dispatch, routing, alerts, and handover."""

    LEAD_S = 120
    VALID_STATUSES = {
        "IDLE",
        "INCIDENT_CREATED",
        "IN_TRANSIT",
        "REROUTING",
        "ARRIVED",
        "HANDOVER_COMPLETE",
        "NO_ROUTE",
    }
    VALID_SPEEDS = {1, 2, 5}

    def __init__(
        self,
        network: RoadNetwork,
        traffic: TrafficSimulator,
        hospitals: list[dict[str, Any]],
        db_path: str = "clearpath.db",
        lookahead_enabled: bool = True,
    ) -> None:
        self.network = network
        self.traffic = traffic
        self.hospitals = hospitals
        self._initial_hospital_beds = {
            hospital["id"]: int(hospital["beds"]) for hospital in hospitals
        }
        self.db_path = db_path
        self.lookahead_enabled = bool(lookahead_enabled)
        self.lookahead = Lookahead(network, traffic)

        if not hasattr(self.network, "signals"):
            signal_junctions(self.network)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

        self.epoch: str = str(uuid.uuid4())
        self.revision: int = 0
        self.status: str = "IDLE"
        self.sim_time_s: float = 0.0
        self.speed: int = 1
        self.reroutes: int = 0
        self.incident: dict[str, Any] | None = None
        self.ranked: list[dict[str, Any]] = []
        self.destination: dict[str, Any] | None = None
        self.route: dict[str, Any] | None = None
        self.alerts: list[dict[str, Any]] = []
        self.timeline: list[dict[str, Any]] = []

        self.edge_times: list[float] = []
        self.edge_distances: list[float] = []
        self.edge_geometries: list[list[list[float]]] = []
        self.edge_idx: int = 0
        self.edge_frac: float = 0.0
        self.position_latlon: tuple[float, float] | None = None
        self._alert_node_indices: dict[str, int] = {}
        self._last_lookahead_s: float = 0.0
        self._baseline_plan: tuple[dict[str, Any], list[tuple[Any, Any]]] | None = None
        self.comparison: dict[str, Any] | None = None
        self.prediction: dict[str, Any] | None = None

    def _init_db(self) -> None:
        """Ensure the append-only SQLite events journal table exists."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                at TEXT,
                kind TEXT,
                payload TEXT,
                sim_time_s REAL
            )
            """
        )
        self._conn.commit()

    def _log_event(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append an event to both the in-memory timeline and SQLite journal."""
        event_id = str(uuid.uuid4())
        at_iso = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps(payload)

        self._conn.execute(
            "INSERT INTO events (id, at, kind, payload, sim_time_s) VALUES (?, ?, ?, ?, ?)",
            (event_id, at_iso, kind, payload_json, float(self.sim_time_s)),
        )
        self._conn.commit()

        event = {
            "id": event_id,
            "at": at_iso,
            "kind": kind,
            "payload": payload,
            "sim_time_s": float(self.sim_time_s),
        }
        self.timeline.append(event)
        return event

    def _load_route_segments(self, route: dict[str, Any]) -> None:
        """Populate per-edge durations, lengths, and geometries from a route dict."""
        self.route = route
        self.edge_times = [
            float(self.network._edge_cost(u, v)) for u, v in route["edges"]
        ]
        self.edge_distances = [
            float(self.network._best_parallel_edge(u, v).get("length", 0.0))
            for u, v in route["edges"]
        ]
        self.edge_geometries = [
            self.network._edge_points(u, v, self.network._best_parallel_edge(u, v))
            for u, v in route["edges"]
        ]

    def _update_position_from_edge(self) -> None:
        """Update position_latlon from current edge_idx and edge_frac."""
        if not self.route or not self.route["nodes"]:
            return
        if self.edge_idx >= len(self.edge_geometries):
            dest_node = self.route["nodes"][-1]
            self.position_latlon = self.network.coords[dest_node]
            return
        self.position_latlon = _interpolate_polyline(
            self.edge_geometries[self.edge_idx], self.edge_frac
        )

    def _remaining_eta_s(self) -> float:
        """Compute remaining travel ETA in seconds from current edge position."""
        if self.status in {"IDLE", "INCIDENT_CREATED", "ARRIVED", "HANDOVER_COMPLETE"}:
            return 0.0
        if not self.edge_times or self.edge_idx >= len(self.edge_times):
            return 0.0
        current_rem = (1.0 - self.edge_frac) * self.edge_times[self.edge_idx]
        return current_rem + sum(self.edge_times[self.edge_idx + 1 :])

    def _remaining_distance_m(self) -> float:
        """Compute remaining route distance in meters from current edge position."""
        if self.status in {"IDLE", "INCIDENT_CREATED", "ARRIVED", "HANDOVER_COMPLETE"}:
            return 0.0
        if not self.edge_distances or self.edge_idx >= len(self.edge_distances):
            return 0.0
        current_rem = (1.0 - self.edge_frac) * self.edge_distances[self.edge_idx]
        return current_rem + sum(self.edge_distances[self.edge_idx + 1 :])

    def _eta_to_node_idx(self, node_idx: int) -> float:
        """Compute ETA in seconds from current position to route node index `node_idx`."""
        if self.edge_idx >= node_idx:
            return 0.0
        current_rem = (1.0 - self.edge_frac) * self.edge_times[self.edge_idx]
        return current_rem + sum(self.edge_times[self.edge_idx + 1 : node_idx])

    def _build_alerts(self) -> None:
        """Create up to 3 pending alerts for intermediate signal junctions on route."""
        self.alerts = []
        self._alert_node_indices = {}
        if not self.route:
            return

        nodes = self.route["nodes"]
        signals = getattr(self.network, "signals", set())

        for idx in range(1, len(nodes) - 1):
            node = nodes[idx]
            if node not in signals:
                continue
            lat, lon = self.network.coords[node]
            alert_id = str(uuid.uuid4())
            self._alert_node_indices[alert_id] = idx
            self.alerts.append(
                {
                    "id": alert_id,
                    "node": _json_node(node),
                    "lat": lat,
                    "lon": lon,
                    "status": "pending",
                    "eta_to_junction_s": round(self._eta_to_node_idx(idx), 2),
                    "acknowledged": False,
                    "acked": False,
                }
            )
            if len(self.alerts) >= 3:
                break

    def _rebuild_alerts_after_reroute(self) -> None:
        """Preserve cleared/kept alerts and populate up to 3 upcoming junction alerts."""
        if not self.route:
            return
        nodes = self.route["nodes"]
        signals = getattr(self.network, "signals", set())

        node_to_new_idx: dict[Any, int] = {}
        for idx in range(1, len(nodes) - 1):
            if nodes[idx] not in node_to_new_idx:
                node_to_new_idx[nodes[idx]] = idx

        kept: list[dict[str, Any]] = []
        new_indices: dict[str, int] = {}
        existing_nodes: set[Any] = set()

        for alert in self.alerts:
            raw_node = next(
                (n for n in nodes if _json_node(n) == alert["node"]), None
            )
            if alert["status"] == "cleared":
                kept.append(alert)
                existing_nodes.add(alert["node"])
            elif raw_node is not None and raw_node in node_to_new_idx:
                new_idx = node_to_new_idx[raw_node]
                alert["eta_to_junction_s"] = round(self._eta_to_node_idx(new_idx), 2)
                kept.append(alert)
                new_indices[alert["id"]] = new_idx
                existing_nodes.add(alert["node"])

        for idx in range(1, len(nodes) - 1):
            if len(kept) >= 3:
                break
            node = nodes[idx]
            j_node = _json_node(node)
            if node in signals and j_node not in existing_nodes:
                lat, lon = self.network.coords[node]
                alert_id = str(uuid.uuid4())
                new_indices[alert_id] = idx
                kept.append(
                    {
                        "id": alert_id,
                        "node": j_node,
                        "lat": lat,
                        "lon": lon,
                        "status": "pending",
                        "eta_to_junction_s": round(self._eta_to_node_idx(idx), 2),
                        "acknowledged": False,
                        "acked": False,
                    }
                )
                existing_nodes.add(j_node)

        self.alerts = kept
        self._alert_node_indices = new_indices

    def _update_alerts(self) -> None:
        """Recompute alert ETAs and advance pending -> active -> cleared transitions."""
        for alert in self.alerts:
            if alert["status"] == "cleared":
                continue

            alert_id = alert["id"]
            if alert_id not in self._alert_node_indices:
                continue
            node_idx = self._alert_node_indices[alert_id]

            if self.status in {"ARRIVED", "HANDOVER_COMPLETE"} or self.edge_idx >= node_idx:
                alert["eta_to_junction_s"] = 0.0
                alert["status"] = "cleared"
                self._log_event(
                    "alert_cleared",
                    {"alert_id": alert_id, "node": alert["node"]},
                )
                continue

            eta = self._eta_to_node_idx(node_idx)
            alert["eta_to_junction_s"] = round(eta, 2)
            if eta <= self.LEAD_S and alert["status"] == "pending":
                alert["status"] = "active"
                self._log_event(
                    "alert_active",
                    {
                        "alert_id": alert_id,
                        "node": alert["node"],
                        "eta_to_junction_s": alert["eta_to_junction_s"],
                    },
                )

    def create_incident(
        self, lat: float, lon: float, category: str, hour: float = 9
    ) -> dict[str, Any]:
        """Register an incident, refresh traffic, rank hospitals, and update state."""
        node = self.network.nearest_node(lat, lon)
        self.traffic.refresh(hour)
        self.ranked = rank_hospitals(
            self.network, (lat, lon), category, hospitals=self.hospitals
        )

        self.incident = {
            "lat": float(lat),
            "lon": float(lon),
            "node": _json_node(node),
            "category": category,
            "hour": float(hour),
        }
        self._baseline_plan = None
        self.comparison = None
        self.prediction = None
        self.status = "INCIDENT_CREATED"
        self.revision += 1
        self._log_event(
            "incident_created",
            {
                "lat": float(lat),
                "lon": float(lon),
                "node": _json_node(node),
                "category": category,
                "hour": float(hour),
                "candidates": len(self.ranked),
            },
        )
        return self.incident

    def dispatch(self, hospital_id: str | None = None) -> dict[str, Any]:
        """Dispatch the ambulance to the chosen (or rank-1) hospital."""
        if not self.incident:
            raise ValueError("No active incident; call create_incident first")
        if not self.ranked:
            self.status = "NO_ROUTE"
            self.revision += 1
            self._log_event("dispatch_failed", {"reason": "no_eligible_hospitals"})
            raise ValueError("No eligible hospitals available for dispatch")

        chosen = None
        if hospital_id is None:
            chosen = self.ranked[0]
        else:
            for item in self.ranked:
                if item["hospital"]["id"] == hospital_id:
                    chosen = item
                    break
            if chosen is None:
                raise KeyError(f"Hospital '{hospital_id}' not found in ranked candidates")

        self.destination = chosen["hospital"]
        self._load_route_segments(chosen["route"])
        self.edge_idx = 0
        self.edge_frac = 0.0
        self._last_lookahead_s = 0.0
        self.prediction = None
        self._update_position_from_edge()
        self.status = "IN_TRANSIT"
        self._build_alerts()
        self._init_baseline_plan()
        self.comparison = self._compute_comparison()
        self.revision += 1

        self._log_event(
            "dispatched",
            {
                "hospital_id": self.destination["id"],
                "hospital_name": self.destination["name"],
                "eta_s": round(chosen["travel_eta_s"], 2),
                "distance_m": round(chosen["distance_m"], 2),
                "alerts_created": len(self.alerts),
            },
        )
        return self.route

    def _sync_dynamic_edge_times(self) -> None:
        """Refresh upcoming edge durations when active spikes are growing."""
        if not self.route or not getattr(self.traffic, "_spikes", None):
            return
        edges = self.route["edges"]
        for idx in range(self.edge_idx, len(edges)):
            u, v = edges[idx]
            cost = float(self.network._edge_cost(u, v))
            if not math.isinf(cost):
                self.edge_times[idx] = cost

    def step(self, dt_s: float = 1.0) -> dict[str, Any]:
        """Advance simulation time by dt_s * speed, move ambulance, and update alerts."""
        if self.status == "IN_TRANSIT":
            sim_dt = float(dt_s) * self.speed
            self.sim_time_s += sim_dt
            self.traffic.tick(self.sim_time_s / 60.0)
            self._sync_dynamic_edge_times()
            remaining_dt = sim_dt

            while remaining_dt > 0.0 and self.edge_idx < len(self.edge_times):
                edge_dur = self.edge_times[self.edge_idx]
                if edge_dur <= 0.0:
                    self.edge_idx += 1
                    self.edge_frac = 0.0
                    continue

                time_left = (1.0 - self.edge_frac) * edge_dur
                if remaining_dt < time_left:
                    self.edge_frac += remaining_dt / edge_dur
                    remaining_dt = 0.0
                else:
                    remaining_dt -= time_left
                    self.edge_idx += 1
                    self.edge_frac = 0.0

            if self.edge_idx >= len(self.edge_times):
                self.status = "ARRIVED"
                self._update_position_from_edge()
                self._update_alerts()
                self.comparison = self._compute_comparison()
                self._log_event(
                    "arrived",
                    {
                        "hospital_id": self.destination["id"] if self.destination else None,
                        "sim_time_s": round(self.sim_time_s, 2),
                    },
                )
            else:
                self._update_position_from_edge()
                self._update_alerts()
                if (
                    self.lookahead_enabled
                    and self.incident is not None
                    and self.sim_time_s - self._last_lookahead_s >= 5.0
                ):
                    self._last_lookahead_s = self.sim_time_s
                    scan_result = self.lookahead.scan(
                        self.route,
                        self.edge_idx,
                        self.incident["hour"],
                        self.sim_time_s / 60.0,
                    )
                    last_scan = getattr(self.lookahead, "last_scan", None)
                    if scan_result is not None:
                        self.prediction = self._format_prediction(
                            scan_result, acted=True
                        )
                        old_eta_s, new_eta_s = self._apply_tail_route(
                            scan_result["alt_route"]
                        )
                        self.comparison = self._compute_comparison()
                        self._log_event(
                            "predictive_reroute",
                            {
                                "lead_min": round(scan_result["lead_min"], 2),
                                "old_eta_s": round(old_eta_s, 2),
                                "new_eta_s": round(new_eta_s, 2),
                                "stay_eta_s": round(scan_result["stay_eta_s"], 2),
                                "alt_eta_s": round(scan_result["alt_eta_s"], 2),
                                "bottleneck_count": len(
                                    scan_result["bottleneck_edges"]
                                ),
                                "reroutes": self.reroutes,
                            },
                        )
                    elif last_scan is not None:
                        self.prediction = self._format_prediction(
                            last_scan, acted=False
                        )
                    else:
                        self.prediction = None

        self.revision += 1
        return self.snapshot()

    def _point_ahead(self, ahead_m: float) -> tuple[float, float]:
        """Return (lat, lon) on the current route `ahead_m` meters ahead of position."""
        if not self.route or not self.edge_distances:
            raise ValueError("No active route")
        if self.edge_idx >= len(self.edge_distances):
            return self.network.coords[self.route["nodes"][-1]]

        rem_dist = float(ahead_m)
        curr_len = self.edge_distances[self.edge_idx]
        curr_rem = (1.0 - self.edge_frac) * curr_len

        if rem_dist <= curr_rem and curr_len > 0.0:
            target_frac = self.edge_frac + rem_dist / curr_len
            return _interpolate_polyline(
                self.edge_geometries[self.edge_idx], target_frac
            )

        rem_dist -= curr_rem
        for idx in range(self.edge_idx + 1, len(self.edge_distances)):
            seg_len = self.edge_distances[idx]
            if rem_dist <= seg_len and seg_len > 0.0:
                return _interpolate_polyline(
                    self.edge_geometries[idx], rem_dist / seg_len
                )
            rem_dist -= seg_len

        return self.network.coords[self.route["nodes"][-1]]

    def _length_weight(
        self, u: Any, v: Any, data: dict[Any, dict[str, Any]]
    ) -> float:
        """Minimum physical road length across parallel edges, ignoring congestion/blocks."""
        return min(float(attr.get("length", 0.0)) for attr in data.values())

    def _init_baseline_plan(self) -> None:
        """Select shortest-distance eligible hospital and its fixed length-only route."""
        self._baseline_plan = None
        if not self.incident:
            return
        origin_node = self.network.nearest_node(
            self.incident["lat"], self.incident["lon"]
        )
        category = self.incident["category"]
        best_dist = float("inf")
        best_plan: tuple[dict[str, Any], list[tuple[Any, Any]]] | None = None

        for hospital in self.hospitals:
            if category not in hospital.get("capabilities", []):
                continue
            if hospital.get("beds", 0) < 1:
                continue
            dest_node = self.network.nearest_node(hospital["lat"], hospital["lon"])
            try:
                nodes = nx.shortest_path(
                    self.network.G, origin_node, dest_node, weight=self._length_weight
                )
            except nx.NetworkXNoPath:
                continue
            edges = list(zip(nodes[:-1], nodes[1:]))
            dist_m = sum(
                self._length_weight(u, v, self.network.G[u][v]) for u, v in edges
            )
            if dist_m < best_dist:
                best_dist = dist_m
                best_plan = (hospital, edges)

        self._baseline_plan = best_plan

    def _compute_comparison(self) -> dict[str, Any] | None:
        """Compare conventional shortest-distance routing vs ClearPath live routing."""
        if (
            self.destination is None
            or self.route is None
            or self.incident is None
        ):
            return None

        if self._baseline_plan is None:
            self._init_baseline_plan()
        if self._baseline_plan is None:
            return None

        baseline_hosp, baseline_edges = self._baseline_plan
        baseline_dest_node = self.network.nearest_node(
            baseline_hosp["lat"], baseline_hosp["lon"]
        )

        baseline_travel_s = 0.0
        for idx, (u, v) in enumerate(baseline_edges):
            if (u, v) in self.network.blocked:
                reroute_added = False
                for back_idx in range(idx, -1, -1):
                    start_node = baseline_edges[back_idx][0]
                    try:
                        detour = self.network.route(start_node, baseline_dest_node)
                        # Subtract any edges walked past start_node if we had to back up
                        for trim_idx in range(back_idx, idx):
                            tu, tv = baseline_edges[trim_idx]
                            baseline_travel_s -= float(self.network._edge_cost(tu, tv))
                        baseline_travel_s += float(detour["eta_s"])
                        reroute_added = True
                        break
                    except nx.NetworkXNoPath:
                        continue
                if not reroute_added:
                    baseline_travel_s = float("inf")
                break
            baseline_travel_s += float(self.network._edge_cost(u, v))

        clearpath_travel_s = float(self.sim_time_s) + self._remaining_eta_s()
        baseline_intake_s = float(baseline_hosp["intake_delay_s"])
        clearpath_intake_s = float(self.destination["intake_delay_s"])

        baseline_ttc_s = baseline_travel_s + baseline_intake_s
        clearpath_ttc_s = clearpath_travel_s + clearpath_intake_s
        saved_s = baseline_ttc_s - clearpath_ttc_s
        saved_pct = (
            (saved_s / baseline_ttc_s * 100.0)
            if (not math.isinf(baseline_ttc_s) and baseline_ttc_s > 0.0)
            else 0.0
        )

        return {
            "baseline": {
                "hospital_name": baseline_hosp["name"],
                "travel_s": round(baseline_travel_s, 2)
                if not math.isinf(baseline_travel_s)
                else None,
                "intake_s": round(baseline_intake_s, 2),
                "time_to_care_s": round(baseline_ttc_s, 2)
                if not math.isinf(baseline_ttc_s)
                else None,
            },
            "clearpath": {
                "hospital_name": self.destination["name"],
                "travel_s": round(clearpath_travel_s, 2),
                "intake_s": round(clearpath_intake_s, 2),
                "time_to_care_s": round(clearpath_ttc_s, 2),
            },
            "saved_s": round(saved_s, 2) if not math.isinf(saved_s) else None,
            "saved_pct": round(saved_pct, 2),
            "note": "Simulated estimate on synthetic data",
        }

    def _format_prediction(
        self, scan_data: dict[str, Any], acted: bool
    ) -> dict[str, Any]:
        """Format Lookahead scan output for snapshot consumption."""
        segments = [
            [list(self.network.coords[u]), list(self.network.coords[v])]
            for u, v in scan_data["bottleneck_edges"]
        ]
        return {
            "lead_min": round(float(scan_data["lead_min"]), 2),
            "bottleneck_segments": segments,
            "stay_eta_s": round(float(scan_data["stay_eta_s"]), 2),
            "alt_eta_s": round(float(scan_data["alt_eta_s"]), 2),
            "acted": bool(acted),
        }

    def inject_congestion(
        self,
        ahead_m: float = 800.0,
        length: int = 8,
        growth_per_min: float = 0.6,
    ) -> list[tuple[Any, Any]]:
        """Inject growing congestion spikes on `length` consecutive route edges ahead."""
        if self.status != "IN_TRANSIT" or not self.route:
            raise ValueError("Congestion can only be injected while IN_TRANSIT")

        edges = self.route["edges"]
        if not edges:
            return []

        if self.edge_idx >= len(edges) - 1:
            target_edges = [edges[-1]]
        else:
            rem_dist = float(ahead_m) - (1.0 - self.edge_frac) * self.edge_distances[
                self.edge_idx
            ]
            start_idx = self.edge_idx + 1
            while start_idx < len(edges) - 1 and rem_dist > 0.0:
                rem_dist -= self.edge_distances[start_idx]
                if rem_dist > 0.0:
                    start_idx += 1
            max_start = max(self.edge_idx + 1, len(edges) - max(1, int(length)))
            start_idx = min(start_idx, max_start)
            target_edges = edges[start_idx : start_idx + max(1, int(length))]

        for u, v in target_edges:
            self.traffic.add_growing_spike(
                u, v, start=2.0, growth_per_min=float(growth_per_min)
            )

        self._sync_dynamic_edge_times()
        self.comparison = self._compute_comparison()
        self.revision += 1
        self._log_event(
            "congestion_injected",
            {
                "ahead_m": ahead_m,
                "length": len(target_edges),
                "growth_per_min": growth_per_min,
                "edges": [[_json_node(u), _json_node(v)] for u, v in target_edges],
            },
        )
        return target_edges

    def inject_blockage(
        self, ahead_m: float = 600.0, radius_m: float = 120.0
    ) -> list[tuple[Any, Any]]:
        """Block edges within radius_m of the route point ahead_m ahead, then reroute."""
        if self.status != "IN_TRANSIT" or not self.route:
            raise ValueError("Blockage can only be injected while IN_TRANSIT")

        lat, lon = self._point_ahead(ahead_m)
        blocked_edges = self.network.block_radius(lat, lon, radius_m=radius_m)
        self.revision += 1
        self._log_event(
            "blockage_injected",
            {
                "lat": lat,
                "lon": lon,
                "ahead_m": ahead_m,
                "radius_m": radius_m,
                "blocked_count": len(blocked_edges),
            },
        )
        self._reroute()
        self.comparison = self._compute_comparison()
        return blocked_edges

    def _apply_tail_route(self, tail_route: dict[str, Any]) -> tuple[float, float]:
        """Splice tail_route onto the remaining current edge and update engine state."""
        assert self.route is not None
        old_eta_s = self._remaining_eta_s()
        curr_u, curr_v = self.route["edges"][self.edge_idx]
        curr_time = self.edge_times[self.edge_idx]
        curr_dist = self.edge_distances[self.edge_idx]
        curr_geom = self.edge_geometries[self.edge_idx]

        new_nodes = [curr_u] + tail_route["nodes"]
        new_edges = [(curr_u, curr_v)] + tail_route["edges"]
        tail_times = [
            float(self.network._edge_cost(u, v)) for u, v in tail_route["edges"]
        ]
        tail_dists = [
            float(self.network._best_parallel_edge(u, v).get("length", 0.0))
            for u, v in tail_route["edges"]
        ]
        tail_geoms = [
            self.network._edge_points(u, v, self.network._best_parallel_edge(u, v))
            for u, v in tail_route["edges"]
        ]

        self.edge_times = [curr_time] + tail_times
        self.edge_distances = [curr_dist] + tail_dists
        self.edge_geometries = [curr_geom] + tail_geoms

        combined_geom: list[list[float]] = []
        for poly in self.edge_geometries:
            for pt in poly:
                if not combined_geom or combined_geom[-1] != pt:
                    combined_geom.append(pt)

        self.route = {
            "nodes": new_nodes,
            "edges": new_edges,
            "geometry": combined_geom,
            "distance_m": sum(self.edge_distances),
            "eta_s": sum(self.edge_times),
        }
        self.edge_idx = 0
        self.reroutes += 1
        self.status = "IN_TRANSIT"
        self._update_position_from_edge()
        self._rebuild_alerts_after_reroute()
        new_eta_s = self._remaining_eta_s()
        return old_eta_s, new_eta_s

    def _reroute(self) -> None:
        """Recompute route from the end node of the current edge to the destination."""
        if not self.route or self.edge_idx >= len(self.route["edges"]):
            return

        old_eta_s = self._remaining_eta_s()
        self.status = "REROUTING"

        _, curr_v = self.route["edges"][self.edge_idx]
        dest_node = self.route["nodes"][-1]

        try:
            tail_route = self.network.route(curr_v, dest_node)
        except nx.NetworkXNoPath:
            self.status = "NO_ROUTE"
            self.revision += 1
            self._log_event(
                "no_route",
                {"old_eta_s": round(old_eta_s, 2), "warning": "NetworkXNoPath"},
            )
            return

        old_eta_s, new_eta_s = self._apply_tail_route(tail_route)
        self.comparison = self._compute_comparison()
        self.revision += 1
        self._log_event(
            "rerouted",
            {
                "old_eta_s": round(old_eta_s, 2),
                "new_eta_s": round(new_eta_s, 2),
                "reroutes": self.reroutes,
            },
        )

    def ack_alert(self, alert_id: str) -> dict[str, Any]:
        """Acknowledge an uncleared alert by id."""
        for alert in self.alerts:
            if alert["id"] == alert_id:
                if alert["status"] == "cleared":
                    raise ValueError("Alert already cleared")
                acknowledged = bool(
                    alert.get("acknowledged", alert.get("acked", False))
                )
                alert["acknowledged"] = True
                alert["acked"] = True
                if not acknowledged:
                    self.revision += 1
                    self._log_event(
                        "alert_acknowledged",
                        {"alert_id": alert_id, "node": alert["node"]},
                    )
                return alert
        raise KeyError(f"Unknown alert id: {alert_id}")

    def mark_ready(self, alert_id: str) -> dict[str, Any]:
        """Mark an active alert ready; acknowledgement is optional."""
        for alert in self.alerts:
            if alert["id"] == alert_id:
                if alert["status"] == "cleared":
                    raise ValueError("Alert already cleared")
                if alert["status"] == "ready":
                    return alert
                if alert["status"] != "active":
                    raise ValueError("Alert is not active")
                alert["status"] = "ready"
                self.revision += 1
                self._log_event(
                    "alert_ready", {"alert_id": alert_id, "node": alert["node"]}
                )
                return alert
        raise KeyError(f"Unknown alert id: {alert_id}")

    def handover(self) -> dict[str, Any]:
        """Complete patient handover upon arrival and decrement destination bed count."""
        if self.status != "ARRIVED":
            raise ValueError(
                f"Handover only allowed when status is ARRIVED (current: {self.status})"
            )
        assert self.destination is not None
        new_beds = max(0, int(self.destination["beds"]) - 1)
        set_beds(self.hospitals, self.destination["id"], new_beds)
        self.status = "HANDOVER_COMPLETE"
        self.revision += 1
        self._log_event(
            "handover_complete",
            {
                "hospital_id": self.destination["id"],
                "hospital_name": self.destination["name"],
                "remaining_beds": new_beds,
            },
        )
        return self.destination

    def set_speed(self, n: int) -> int:
        """Set simulation speed multiplier (1, 2, or 5)."""
        if n not in self.VALID_SPEEDS:
            raise ValueError(f"Speed must be one of {sorted(self.VALID_SPEEDS)}")
        self.speed = int(n)
        self.revision += 1
        self._log_event("speed_changed", {"speed": self.speed})
        return self.speed

    def reset(self) -> None:
        """Clear network blocks and in-memory simulation state while keeping the SQLite DB."""
        self.network.unblock_all()
        self.traffic.reset()
        self.lookahead.last_scan = None
        self.lookahead_enabled = True
        for hospital in self.hospitals:
            if hospital["id"] in self._initial_hospital_beds:
                hospital["beds"] = self._initial_hospital_beds[hospital["id"]]
        self.epoch = str(uuid.uuid4())
        self.revision = 0
        self.status = "IDLE"
        self.sim_time_s = 0.0
        self.speed = 1
        self.reroutes = 0
        self.incident = None
        self.ranked = []
        self.destination = None
        self.route = None
        self.alerts = []
        self.timeline = []
        self.edge_times = []
        self.edge_distances = []
        self.edge_geometries = []
        self.edge_idx = 0
        self.edge_frac = 0.0
        self.position_latlon = None
        self._alert_node_indices = {}
        self._last_lookahead_s = 0.0
        self._baseline_plan = None
        self.comparison = None
        self.prediction = None

    def _progress_pct(self) -> float:
        """Return route completion percentage in [0.0, 100.0]."""
        if self.status in {"IDLE", "INCIDENT_CREATED"} or not self.route:
            return 0.0
        if self.status in {"ARRIVED", "HANDOVER_COMPLETE"}:
            return 100.0
        total_dist = float(self.route.get("distance_m", 0.0))
        if total_dist <= 0.0:
            return 0.0
        rem_dist = self._remaining_distance_m()
        pct = ((total_dist - rem_dist) / total_dist) * 100.0
        return round(max(0.0, min(100.0, pct)), 1)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the current engine state."""
        light_ranked = [
            {
                "rank": item["rank"],
                "hospital": dict(item["hospital"]),
                "travel_eta_s": round(item["travel_eta_s"], 2),
                "intake_delay_s": round(item["intake_delay_s"], 2),
                "time_to_care_s": round(item["time_to_care_s"], 2),
                "distance_m": round(item["distance_m"], 2),
            }
            for item in self.ranked
        ]
        next_alert = next(
            (dict(a) for a in self.alerts if a["status"] != "cleared"), None
        )
        return {
            "epoch": self.epoch,
            "revision": self.revision,
            "status": self.status,
            "sim_time_s": round(self.sim_time_s, 2),
            "speed": self.speed,
            "incident": self.incident,
            "destination": dict(self.destination) if self.destination else None,
            "position": list(self.position_latlon) if self.position_latlon else None,
            "route_geometry": self.route["geometry"] if self.route else [],
            "remaining_eta_s": round(self._remaining_eta_s(), 2),
            "remaining_distance_m": round(self._remaining_distance_m(), 2),
            "progress_pct": self._progress_pct(),
            "alerts": [dict(a) for a in self.alerts],
            "next_alert": next_alert,
            "ranked": light_ranked,
            "reroutes": self.reroutes,
            "lookahead_enabled": self.lookahead_enabled,
            "comparison": self.comparison,
            "prediction": self.prediction,
            "timeline": self.timeline[-20:],
        }
