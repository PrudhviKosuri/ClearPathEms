"""Offline verification tests for RoadNetwork in network.py."""

from __future__ import annotations

import time

import networkx as nx

from network import RoadNetwork

BENZ_CIRCLE = (16.50565, 80.64855)
GOVT_GENERAL_HOSPITAL = (16.5130963, 80.6187886)


def main() -> None:
    net = RoadNetwork("data/vijayawada.graphml")

    # 1. Baseline route
    baseline = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    assert baseline["nodes"], "Baseline route should contain nodes"
    assert baseline["edges"], "Baseline route should contain edges"
    assert baseline["distance_m"] > 0
    assert baseline["eta_s"] > 0
    assert all(
        baseline["geometry"][i] != baseline["geometry"][i + 1]
        for i in range(len(baseline["geometry"]) - 1)
    ), "Route geometry must not have duplicate consecutive points"

    print(
        f"Baseline ETA: {baseline['eta_s']:.1f} s ({baseline['eta_s'] / 60.0:.2f} min), "
        f"Distance: {baseline['distance_m']:.1f} m ({baseline['distance_m'] / 1000.0:.2f} km)"
    )

    # 2. Block middle edge and reroute
    mid_idx = len(baseline["edges"]) // 2
    blocked_edge = baseline["edges"][mid_idx]
    net.block_edge(*blocked_edge)

    detour = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    assert blocked_edge not in detour["edges"], "New route must not contain blocked edge"
    assert detour["eta_s"] >= baseline["eta_s"], "Blocked-edge detour ETA must be >= baseline"
    print(
        f"After blocking middle edge {blocked_edge}: "
        f"New ETA: {detour['eta_s']:.1f} s ({detour['eta_s'] / 60.0:.2f} min)"
    )

    # 3. Unblock, apply congestion x5 to 5 consecutive middle edges, reroute
    net.unblock_all()
    assert not net.blocked
    start = max(0, mid_idx - 2)
    congested_edges = baseline["edges"][start : start + 5]
    for u, v in congested_edges:
        net.set_congestion(u, v, 5.0)

    congested = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    route_changed = congested["edges"] != baseline["edges"]
    eta_delta = congested["eta_s"] - baseline["eta_s"]
    assert eta_delta >= 0.0, "Congested route ETA must be >= baseline"
    print(
        f"After 5x congestion on {len(congested_edges)} middle edges: "
        f"route_changed={route_changed}, ETA={congested['eta_s']:.1f} s, "
        f"ETA delta=+{eta_delta:.1f} s"
    )

    # Verify blocking all outgoing edges raises NetworkXNoPath (inf is treated as unusable)
    net.clear_congestion()
    o_node = baseline["nodes"][0]
    d_node = baseline["nodes"][-1]
    for _, nbr in list(net.G.out_edges(o_node)):
        net.block_edge(o_node, nbr)
    try:
        net.route(o_node, d_node)
        raise AssertionError("Expected NetworkXNoPath when all outgoing edges are blocked")
    except nx.NetworkXNoPath:
        pass
    net.unblock_all()

    # 4. Junction count (and cache check)
    junctions = net.junction_nodes()
    assert junctions is net.junction_nodes(), "junction_nodes() should return cached set"
    assert len(junctions) > 0
    print(f"Junction count (degree >= 6): {len(junctions)}")

    # 5. Time one route call
    t0 = time.perf_counter()
    timed_route = net.route_from_coords(BENZ_CIRCLE, GOVT_GENERAL_HOSPITAL)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert timed_route["edges"] == baseline["edges"]
    print(f"Single route_from_coords call time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
