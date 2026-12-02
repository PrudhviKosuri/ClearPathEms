"""Offline verification tests for hospitals.py."""

from __future__ import annotations

import copy

from hospitals import (
    HOSPITALS,
    nearest_by_distance,
    rank_hospitals,
    set_beds,
    set_ready,
    verify_hospital_snapping,
)
from network import RoadNetwork
from traffic import TrafficSimulator

BENZ_CIRCLE = (16.50565, 80.64855)
NEAR_GGH = (16.5120, 80.6210)


def print_ranking_table(title: str, ranked: list[dict]) -> None:
    """Print formatted hospital ranking table."""
    print(f"\n{title}")
    print(
        f"{'Rank':<5} {'Name':<34} {'Travel (min)':>12} "
        f"{'Intake (min)':>12} {'Time-to-Care (min)':>18}"
    )
    print("-" * 85)
    for item in ranked:
        print(
            f"{item['rank']:<5} "
            f"{item['hospital']['name']:<34} "
            f"{item['travel_eta_s'] / 60.0:>12.2f} "
            f"{item['intake_delay_s'] / 60.0:>12.2f} "
            f"{item['time_to_care_s'] / 60.0:>18.2f}"
        )


def main() -> None:
    net = RoadNetwork("data/vijayawada.graphml")
    sim = TrafficSimulator(net)
    sim.refresh(hour=9)

    snap_distances = verify_hospital_snapping(net)
    print("Hospital snap distances (m):", {k: round(v, 1) for k, v in snap_distances.items()})
    assert all(dist <= 300.0 for dist in snap_distances.values())

    hospitals = copy.deepcopy(HOSPITALS)

    # 1. Rank for "trauma" from Benz Circle at hour 9
    ranked = rank_hospitals(net, BENZ_CIRCLE, "trauma", hospitals=hospitals)
    print_ranking_table("Trauma ranking from Benz Circle (hour=9):", ranked)

    ranked_ids = [item["hospital"]["id"] for item in ranked]
    assert "city_clinic" not in ranked_ids, "Zero-bed city_clinic must be absent"
    assert "ramesh" not in ranked_ids, "Ramesh Ring Road lacks trauma capability"

    # Also verify city_clinic is filtered out even when querying "general"
    general_ranked = rank_hospitals(net, BENZ_CIRCLE, "general", hospitals=hospitals)
    assert "city_clinic" not in [item["hospital"]["id"] for item in general_ranked]

    # 2. Check nearest_by_distance agreement at Benz Circle
    nearest = nearest_by_distance(net, BENZ_CIRCLE, "trauma", hospitals=hospitals)
    assert nearest is not None
    agrees = nearest["hospital"]["id"] == ranked[0]["hospital"]["id"]
    print(
        f"\nBenz Circle nearest_by_distance: {nearest['hospital']['name']} "
        f"({nearest['distance_m']:.1f} m) | agrees with rank 1: {agrees}"
    )

    # 3. Set top hospital's beds to 0, re-rank, and assert it disappears
    top_id = ranked[0]["hospital"]["id"]
    set_beds(hospitals, top_id, 0)
    reranked = rank_hospitals(net, BENZ_CIRCLE, "trauma", hospitals=hospitals)
    print_ranking_table(f"After setting '{top_id}' beds=0:", reranked)
    reranked_ids = [item["hospital"]["id"] for item in reranked]
    assert top_id not in reranked_ids, f"Hospital {top_id} should disappear when beds=0"

    # Verify ready is informational only (does not filter out hospitals)
    fresh_hospitals = copy.deepcopy(HOSPITALS)
    set_ready(fresh_hospitals, "aster", True)
    ready_ranked = rank_hospitals(net, BENZ_CIRCLE, "trauma", hospitals=fresh_hospitals)
    assert "aster" in [item["hospital"]["id"] for item in ready_ranked]
    set_ready(fresh_hospitals, "aster", False)
    unready_ranked = rank_hospitals(net, BENZ_CIRCLE, "trauma", hospitals=fresh_hospitals)
    assert "aster" in [item["hospital"]["id"] for item in unready_ranked]

    # 4. Demo divergence scenario: near GGH, shortest distance != fastest time-to-care
    demo_hospitals = copy.deepcopy(HOSPITALS)
    near_ggh_ranked = rank_hospitals(net, NEAR_GGH, "trauma", hospitals=demo_hospitals)
    near_ggh_nearest = nearest_by_distance(
        net, NEAR_GGH, "trauma", hospitals=demo_hospitals
    )
    assert near_ggh_nearest is not None and near_ggh_ranked
    near_ggh_agrees = (
        near_ggh_nearest["hospital"]["id"] == near_ggh_ranked[0]["hospital"]["id"]
    )
    print_ranking_table(
        "Divergence scenario from near GGH (16.5120, 80.6210) [synthetic intake delays]:",
        near_ggh_ranked,
    )
    print(
        f"\nNear GGH nearest_by_distance: {near_ggh_nearest['hospital']['name']} "
        f"({near_ggh_nearest['distance_m']:.1f} m) | "
        f"rank 1 (time-to-care): {near_ggh_ranked[0]['hospital']['name']} | "
        f"agrees: {near_ggh_agrees}"
    )
    assert not near_ggh_agrees, "Expected nearest_by_distance to differ from rank 1 near GGH"


if __name__ == "__main__":
    main()
