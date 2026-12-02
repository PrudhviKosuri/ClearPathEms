"""Benchmark predictive lookahead rerouting across 20 deterministic scenarios."""

from __future__ import annotations

import argparse
import copy
import math
import random
import statistics
from typing import Any

from engine import Engine
from hospitals import HOSPITALS
from network import RoadNetwork
from traffic import TrafficSimulator

BENZ_CIRCLE = (16.50565, 80.64855)
NUM_SCENARIOS = 20


def _random_point_near(
    rng: random.Random, center: tuple[float, float], max_radius_m: float = 2500.0
) -> tuple[float, float]:
    """Sample a random (lat, lon) uniformly within max_radius_m of center."""
    lat0, lon0 = center
    r_m = max_radius_m * math.sqrt(rng.random())
    angle = rng.uniform(0.0, 2.0 * math.pi)
    dlat = (r_m * math.cos(angle)) / 111320.0
    dlon = (r_m * math.sin(angle)) / (111320.0 * math.cos(math.radians(lat0)))
    return (lat0 + dlat, lon0 + dlon)


def _run_scenario(
    net: RoadNetwork,
    origin: tuple[float, float],
    dest_id: str,
    spike_edges: list[tuple[Any, Any]],
    lookahead_enabled: bool,
    hour: float = 9.0,
) -> tuple[float, int]:
    """Run one simulation to arrival and return (arrival_time_s, reroutes)."""
    net.unblock_all()
    sim = TrafficSimulator(net)
    engine = Engine(
        net,
        sim,
        copy.deepcopy(HOSPITALS),
        db_path=":memory:",
        lookahead_enabled=lookahead_enabled,
    )
    engine.create_incident(origin[0], origin[1], "trauma", hour=hour)
    engine.dispatch(hospital_id=dest_id)
    for u, v in spike_edges:
        sim.add_growing_spike(u, v, start=2.0, growth_per_min=0.6)

    max_steps = 3600
    steps = 0
    while engine.status == "IN_TRANSIT" and steps < max_steps:
        sim.tick(engine.sim_time_s / 60.0)
        engine.step(1.0)
        steps += 1

    engine._conn.close()
    return engine.sim_time_s, engine.reroutes


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark mode selection."""
    parser = argparse.ArgumentParser(
        description="Benchmark predictive lookahead rerouting."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "corridor"],
        default="single",
        help="Spike mode: single middle edge or 8-edge middle corridor.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    net = RoadNetwork("data/vijayawada.graphml")
    rng = random.Random(42)

    hospital_coords = {
        h["id"]: (h["lat"], h["lon"]) for h in HOSPITALS if h["id"] in {"ggh", "aster"}
    }

    min_edges = 12 if args.mode == "corridor" else 4
    scenarios: list[tuple[tuple[float, float], str, list[tuple[Any, Any]]]] = []
    skipped = 0

    setup_sim = TrafficSimulator(net)
    setup_sim.refresh(hour=9, seed=42)

    while len(scenarios) < NUM_SCENARIOS:
        origin = _random_point_near(rng, BENZ_CIRCLE, max_radius_m=2500.0)
        dest_id = rng.choice(["ggh", "aster"])
        try:
            baseline = net.route_from_coords(origin, hospital_coords[dest_id])
        except Exception:
            skipped += 1
            continue
        edges = baseline["edges"]
        if len(edges) < min_edges:
            skipped += 1
            continue

        if args.mode == "corridor":
            mid_start = len(edges) // 2 - 4
            spike_edges = edges[mid_start : mid_start + 8]
        else:
            spike_edges = [edges[len(edges) // 2]]
        scenarios.append((origin, dest_id, spike_edges))

    print(f"Mode: {args.mode} | Skipped (< {min_edges} edges): {skipped}")
    print(
        f"{'#':<3} {'Dest':<6} {'Origin':<22} "
        f"{'No-LA (s)':>10} {'LA (s)':>10} {'Red (%)':>9} {'Reroutes':>9}"
    )
    print("-" * 76)

    reductions: list[float] = []
    no_benefit_count = 0

    for idx, (origin, dest_id, spike_edges) in enumerate(scenarios, start=1):
        t_no_la, _ = _run_scenario(
            net, origin, dest_id, spike_edges, lookahead_enabled=False
        )
        t_la, reroutes_la = _run_scenario(
            net, origin, dest_id, spike_edges, lookahead_enabled=True
        )
        red_pct = ((t_no_la - t_la) / t_no_la * 100.0) if t_no_la > 0 else 0.0
        reductions.append(red_pct)
        if red_pct <= 0.0:
            no_benefit_count += 1

        origin_str = f"({origin[0]:.4f}, {origin[1]:.4f})"
        print(
            f"{idx:<3} {dest_id:<6} {origin_str:<22} "
            f"{t_no_la:>10.1f} {t_la:>10.1f} {red_pct:>8.2f}% {reroutes_la:>9}"
        )

    mean_red = statistics.fmean(reductions)
    median_red = statistics.median(reductions)
    print("-" * 76)
    print(f"Mean reduction:   {mean_red:.2f}%")
    print(f"Median reduction: {median_red:.2f}%")
    print(f"Scenarios with no benefit: {no_benefit_count} / {NUM_SCENARIOS}")


if __name__ == "__main__":
    main()
