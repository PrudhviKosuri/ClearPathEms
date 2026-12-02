"""Offline road network routing model for emergency vehicle dispatch."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import osmnx as ox
from shapely import wkt


class RoadNetwork:
    """Directed road network supporting dynamic edge blocking and congestion."""

    EMERGENCY_FACTOR = 0.8

    def __init__(self, path: str = "data/vijayawada.graphml") -> None:
        """Load a saved GraphML road network and initialize routing state."""
        self.G: nx.MultiDiGraph = ox.load_graphml(path)
        self.coords: dict[Any, tuple[float, float]] = {
            node: (float(data["y"]), float(data["x"]))
            for node, data in self.G.nodes(data=True)
        }
        self.blocked: set[tuple[Any, Any]] = set()
        self.congestion: dict[tuple[Any, Any], float] = {}
        self._junction_cache: set[Any] | None = None

    def _best_parallel_edge(self, u: Any, v: Any) -> dict[str, Any]:
        """Return the attribute dict of the minimum travel_time parallel edge (u, v)."""
        parallel_edges = self.G[u][v]
        return min(
            parallel_edges.values(),
            key=lambda attr: float(attr["travel_time"]),
        )

    def _edge_cost(self, u: Any, v: Any) -> float:
        """Return effective ambulance travel time (seconds) for (u, v), or inf if blocked."""
        if (u, v) in self.blocked:
            return float("inf")
        best_attr = self._best_parallel_edge(u, v)
        base_time = float(best_attr["travel_time"])
        multiplier = self.congestion.get((u, v), 1.0)
        return base_time * multiplier * self.EMERGENCY_FACTOR

    def _weight(self, u: Any, v: Any, data: dict[Any, dict[str, Any]]) -> float | None:
        """NetworkX MultiDiGraph weight callable; returns None for inf so blocked edges are skipped."""
        cost = self._edge_cost(u, v)
        if math.isinf(cost):
            return None
        return cost

    def nearest_node(self, lat: float, lon: float) -> Any:
        """Return the nearest graph node to the given (lat, lon) coordinates."""
        return ox.distance.nearest_nodes(self.G, X=lon, Y=lat)

    def _edge_points(self, u: Any, v: Any, attr: dict[str, Any]) -> list[list[float]]:
        """Extract [lat, lon] polyline points for edge (u, v)."""
        geom = attr.get("geometry")
        if geom is not None:
            if isinstance(geom, str):
                geom = wkt.loads(geom)
            if hasattr(geom, "coords"):
                return [[float(y), float(x)] for x, y in geom.coords]
        return [list(self.coords[u]), list(self.coords[v])]

    def route(self, origin_node: Any, dest_node: Any) -> dict[str, Any]:
        """Compute the fastest route between two graph nodes."""
        nodes = nx.shortest_path(self.G, origin_node, dest_node, weight=self._weight)
        edges = list(zip(nodes[:-1], nodes[1:]))

        distance_m = 0.0
        eta_s = 0.0
        geometry: list[list[float]] = []

        for u, v in edges:
            best_attr = self._best_parallel_edge(u, v)
            distance_m += float(best_attr.get("length", 0.0))
            eta_s += self._edge_cost(u, v)
            for point in self._edge_points(u, v, best_attr):
                if not geometry or geometry[-1] != point:
                    geometry.append(point)

        if not edges:
            geometry = [list(self.coords[origin_node])]

        return {
            "nodes": nodes,
            "geometry": geometry,
            "distance_m": distance_m,
            "eta_s": eta_s,
            "edges": edges,
        }

    def route_from_coords(
        self,
        origin_latlon: tuple[float, float],
        dest_latlon: tuple[float, float],
    ) -> dict[str, Any]:
        """Snap (lat, lon) endpoints to nearest nodes and compute the fastest route."""
        origin_node = self.nearest_node(origin_latlon[0], origin_latlon[1])
        dest_node = self.nearest_node(dest_latlon[0], dest_latlon[1])
        return self.route(origin_node, dest_node)

    def block_edge(self, u: Any, v: Any, both_directions: bool = False) -> None:
        """Block directed edge (u, v), and optionally (v, u)."""
        self.blocked.add((u, v))
        if both_directions:
            self.blocked.add((v, u))

    def block_corridor(self, nodes_slice: list[Any] | tuple[Any, ...]) -> list[tuple[Any, Any]]:
        """Block every consecutive (u, v) edge in nodes_slice and return the blocked edges."""
        nodes = list(nodes_slice)
        blocked_edges: list[tuple[Any, Any]] = []
        for u, v in zip(nodes[:-1], nodes[1:]):
            self.block_edge(u, v)
            blocked_edges.append((u, v))
        return blocked_edges

    def block_radius(
        self, lat: float, lon: float, radius_m: float = 120.0
    ) -> list[tuple[Any, Any]]:
        """Block every directed edge (u, v) with either endpoint within radius_m of (lat, lon)."""
        cos_lat = math.cos(math.radians(lat))
        r_earth = 6371009.0
        nearby: set[Any] = set()
        for node, (nlat, nlon) in self.coords.items():
            dlat = math.radians(nlat - lat)
            dlon = math.radians(nlon - lon) * cos_lat
            if r_earth * math.hypot(dlat, dlon) <= radius_m:
                nearby.add(node)

        blocked_edges: list[tuple[Any, Any]] = []
        seen: set[tuple[Any, Any]] = set()
        for node in nearby:
            for u, v in list(self.G.out_edges(node)) + list(self.G.in_edges(node)):
                if (u, v) not in seen:
                    seen.add((u, v))
                    self.block_edge(u, v)
                    blocked_edges.append((u, v))
        return blocked_edges

    def unblock_all(self) -> None:
        """Remove all edge blocks."""
        self.blocked.clear()

    def set_congestion(self, u: Any, v: Any, multiplier: float) -> None:
        """Set a travel-time congestion multiplier for directed edge (u, v)."""
        self.congestion[(u, v)] = float(multiplier)

    def clear_congestion(self) -> None:
        """Reset all edge congestion multipliers to free flow."""
        self.congestion.clear()

    def junction_nodes(self) -> set[Any]:
        """Return and cache nodes with total degree (in + out) >= 6."""
        if self._junction_cache is None:
            self._junction_cache = {
                node for node in self.G.nodes() if self.G.degree(node) >= 6
            }
        return self._junction_cache
