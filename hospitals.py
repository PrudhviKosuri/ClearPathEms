"""Hospital registry, time-to-care ranking, and capacity helpers."""

from __future__ import annotations

from typing import Any

import networkx as nx
import osmnx as ox

from network import RoadNetwork

HOSPITALS: list[dict[str, Any]] = [
    {
        "id": "ggh",
        "name": "Government General Hospital",
        "lat": 16.5130963,
        "lon": 80.6187886,
        "capabilities": ["trauma", "cardiac", "general"],
        "beds": 3,
        "intake_delay_s": 420,
        "ready": False,
    },
    {
        "id": "aster",
        "name": "Aster Ramesh Hospital - MG Road",
        "lat": 16.5028427,
        "lon": 80.6388938,
        "capabilities": ["trauma", "cardiac", "general"],
        "beds": 2,
        "intake_delay_s": 240,
        "ready": False,
    },
    {
        "id": "ramesh",
        "name": "Ramesh Hospital - Ring Road",
        "lat": 16.507158,
        "lon": 80.659683,
        "capabilities": ["cardiac", "general"],
        "beds": 1,
        "intake_delay_s": 300,
        "ready": False,
    },
    {
        "id": "city_clinic",
        "name": "City Clinic",
        "lat": 16.5200,
        "lon": 80.6300,
        "capabilities": ["general"],
        "beds": 0,
        "intake_delay_s": 120,
        "ready": False,
    },
]


def _evaluate_candidates(
    network: RoadNetwork,
    origin_latlon: tuple[float, float],
    category: str,
    hospitals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Filter eligible, reachable hospitals and compute route & time-to-care metrics."""
    pool = HOSPITALS if hospitals is None else hospitals
    results: list[dict[str, Any]] = []

    for hospital in pool:
        if category not in hospital.get("capabilities", []):
            continue
        if hospital.get("beds", 0) < 1:
            continue

        try:
            route = network.route_from_coords(
                origin_latlon, (hospital["lat"], hospital["lon"])
            )
        except nx.NetworkXNoPath:
            continue

        travel_eta_s = float(route["eta_s"])
        intake_delay_s = float(hospital["intake_delay_s"])
        results.append(
            {
                "hospital": hospital,
                "travel_eta_s": travel_eta_s,
                "intake_delay_s": intake_delay_s,
                "time_to_care_s": travel_eta_s + intake_delay_s,
                "distance_m": float(route["distance_m"]),
                "route": route,
            }
        )

    return results


def rank_hospitals(
    network: RoadNetwork,
    origin_latlon: tuple[float, float],
    category: str,
    hospitals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rank eligible hospitals ascending by time_to_care_s (travel ETA + intake delay)."""
    candidates = _evaluate_candidates(network, origin_latlon, category, hospitals)
    candidates.sort(key=lambda item: item["time_to_care_s"])
    for idx, item in enumerate(candidates, start=1):
        item["rank"] = idx
    return candidates


def nearest_by_distance(
    network: RoadNetwork,
    origin_latlon: tuple[float, float],
    category: str,
    hospitals: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return the eligible hospital with the shortest road distance, or None."""
    candidates = _evaluate_candidates(network, origin_latlon, category, hospitals)
    if not candidates:
        return None
    return min(candidates, key=lambda item: item["distance_m"])


def set_beds(
    hospitals: list[dict[str, Any]], id: str, beds: int
) -> dict[str, Any]:
    """Update bed count for the hospital matching `id`."""
    for hospital in hospitals:
        if hospital["id"] == id:
            hospital["beds"] = int(beds)
            return hospital
    raise KeyError(f"Unknown hospital id: {id}")


def set_ready(
    hospitals: list[dict[str, Any]], id: str, ready: bool
) -> dict[str, Any]:
    """Update readiness status for the hospital matching `id`."""
    for hospital in hospitals:
        if hospital["id"] == id:
            hospital["ready"] = bool(ready)
            return hospital
    raise KeyError(f"Unknown hospital id: {id}")


def verify_hospital_snapping(
    network: RoadNetwork,
    hospitals: list[dict[str, Any]] | None = None,
    threshold_m: float = 300.0,
) -> dict[str, float]:
    """Verify every hospital snaps within `threshold_m` of a graph node; warn if not."""
    pool = HOSPITALS if hospitals is None else hospitals
    distances: dict[str, float] = {}
    for hospital in pool:
        node = network.nearest_node(hospital["lat"], hospital["lon"])
        nlat, nlon = network.coords[node]
        dist_m = float(
            ox.distance.great_circle(hospital["lat"], hospital["lon"], nlat, nlon)
        )
        distances[hospital["id"]] = dist_m
        if dist_m > threshold_m:
            print(
                f"WARNING: Hospital '{hospital['id']}' ({hospital['name']}) snapped "
                f"{dist_m:.1f} m from nearest node (exceeds {threshold_m:.0f} m)."
            )
    return distances
