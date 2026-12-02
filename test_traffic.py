"""Offline verification tests for traffic.py and RoadNetwork.block_corridor."""

from __future__ import annotations

from network import RoadNetwork
from traffic import TrafficSimulator

BENZ_CIRCLE = (16.50565, 80.64855)
GOVT_GENERAL_HOSPITAL = (16.5130963, 80.6187886)


def main() -> None:
    net = RoadNetwork("data/vijayawada.graphml")
    sim = TrafficSimulator(net)

    # 1. Refresh at hour=9, and verify time-of-day ETAs (hour=3 vs hour=9 vs hour=18)
    sim.refresh(hour=9)
    route_9 = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    congestion_9_copy = dict(net.congestion)
    sim.refresh(hour=9, seed=42)
    assert net.congestion == congestion_9_copy, "refresh must be deterministic for a seed"

    sim.refresh(hour=3)
    route_3 = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)

    sim.refresh(hour=18)
    route_18 = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)

    print(
        f"ETA by hour -> 03:00: {route_3['eta_s']:.1f} s | "
        f"09:00: {route_9['eta_s']:.1f} s | "
        f"18:00: {route_18['eta_s']:.1f} s"
    )
    assert route_9["eta_s"] > route_3["eta_s"], "09:00 ETA must exceed 03:00 ETA"

    # 2. Block 8 consecutive middle nodes on the baseline (hour=9) route
    sim.refresh(hour=9)
    baseline = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    mid_node_start = max(0, len(baseline["nodes"]) // 2 - 4)
    corridor_nodes = baseline["nodes"][mid_node_start : mid_node_start + 8]
    assert len(corridor_nodes) == 8

    blocked_edges = net.block_corridor(corridor_nodes)
    assert len(blocked_edges) == 7
    detour = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    avoids_all = all(edge not in detour["edges"] for edge in blocked_edges)
    eta_delta = detour["eta_s"] - baseline["eta_s"]
    assert avoids_all, "Detour must avoid every edge blocked by block_corridor"
    assert eta_delta >= 0.0, "Detour ETA must be >= baseline ETA"
    print(
        f"After blocking 8-node corridor ({len(blocked_edges)} edges): "
        f"avoids_all_blocked={avoids_all}, ETA delta=+{eta_delta:.1f} s "
        f"({baseline['eta_s']:.1f} s -> {detour['eta_s']:.1f} s)"
    )

    net.unblock_all()

    # 3. Signal junctions count and overlap with baseline route
    signals = net.signal_nodes()
    assert hasattr(net, "signals") and net.signals is signals
    assert net.signal_nodes() is signals, "signal_nodes() must return cached signals"
    on_route = [n for n in baseline["nodes"] if n in signals]
    print(
        f"Signal junctions: {len(signals)} total, "
        f"{len(on_route)} on baseline route"
    )

    # 4. Verify spike_corridor and growing spike forecast cap at 8.0
    spiked = sim.spike_corridor(baseline["nodes"], mid_node_start, length=4, multiplier=6.0)
    assert len(spiked) == 4
    sample_edge = spiked[0]
    sim.add_growing_spike(*sample_edge, start=2.0, growth_per_min=0.4)
    f_0 = sim.forecast(*sample_edge, minutes_ahead=0, hour=9)
    f_10 = sim.forecast(*sample_edge, minutes_ahead=10, hour=9)
    f_30 = sim.forecast(*sample_edge, minutes_ahead=30, hour=9)
    assert f_10 > f_0
    # At 15 min: 2.0 + 0.4*15 = 8.0 (capped); at 30 min spike contribution remains 8.0
    base_30 = sim.time_profile(9 + 30 / 60.0) * sim._noise.get(sample_edge, 1.0)
    assert abs((f_30 - base_30) - 8.0) < 1e-6, "Growing spike must cap at 8.0"


if __name__ == "__main__":
    main()
