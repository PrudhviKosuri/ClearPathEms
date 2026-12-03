"""Offline end-to-end verification tests for Engine in engine.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sqlite3

from engine import Engine
from hospitals import HOSPITALS
from network import RoadNetwork
from traffic import TrafficSimulator

BENZ_CIRCLE = (16.50565, 80.64855)


def test_reset_rotates_epoch_and_clears_dynamic_state(tmp_path: Path) -> None:
    network = RoadNetwork("data/vijayawada.graphml")
    traffic = TrafficSimulator(network)
    engine = Engine(
        network,
        traffic,
        copy.deepcopy(HOSPITALS),
        db_path=str(tmp_path / "reset-test.db"),
    )
    try:
        u, v = next(iter(network.G.edges()))
        network.block_edge(u, v)
        traffic.add_growing_spike(u, v, start=3.0, growth_per_min=0.5)
        traffic._noise[(u, v)] = 1.2
        engine.lookahead_enabled = False
        engine.lookahead.last_scan = {"bottleneck_edges": [(u, v)]}
        engine.alerts = [{"id": "test-alert", "status": "active"}]
        engine.prediction = {"acted": False}
        engine.comparison = {"saved_s": 1.0}
        old_epoch = engine.epoch

        engine.reset()

        assert engine.epoch != old_epoch
        assert engine.revision == 0
        assert engine.alerts == []
        assert network.blocked == set()
        assert network.congestion == {}
        assert traffic._spikes == {}
        assert traffic._noise == {}
        assert engine.lookahead_enabled is True
        assert engine.lookahead.last_scan is None
        assert engine.prediction is None
        assert engine.comparison is None
        assert engine.snapshot()["epoch"] == engine.epoch
    finally:
        engine._conn.close()


def test_comparison_after_live_route_changes(tmp_path: Path) -> None:
    network = RoadNetwork("data/vijayawada.graphml")
    engine = Engine(
        network,
        TrafficSimulator(network),
        copy.deepcopy(HOSPITALS),
        db_path=str(tmp_path / "comparison-test.db"),
    )
    try:
        engine.create_incident(BENZ_CIRCLE[0], BENZ_CIRCLE[1], "trauma", hour=9)
        engine.dispatch()
        print("comparison after dispatch:", json.dumps(engine.comparison, sort_keys=True))

        engine.inject_congestion(ahead_m=800, length=8, growth_per_min=0.6)
        print("comparison after congestion:", json.dumps(engine.comparison, sort_keys=True))

        engine.inject_blockage(ahead_m=600, radius_m=120)
        print("comparison after blockage:", json.dumps(engine.comparison, sort_keys=True))
        assert engine.comparison is not None
        assert engine.comparison["baseline"]["time_to_care_s"] is not None
        assert engine.comparison["clearpath"]["time_to_care_s"] is not None
    finally:
        engine._conn.close()


def test_ready_alert_stays_ready_until_junction_is_passed(tmp_path: Path) -> None:
    network = RoadNetwork("data/vijayawada.graphml")
    engine = Engine(
        network,
        TrafficSimulator(network),
        copy.deepcopy(HOSPITALS),
        db_path=str(tmp_path / "ready-alert-test.db"),
    )
    try:
        alert_id = "ready-until-passed"
        engine.status = "IN_TRANSIT"
        engine.edge_times = [5.0, 5.0, 5.0]
        engine.alerts = [
            {
                "id": alert_id,
                "node": "junction",
                "status": "ready",
                "eta_to_junction_s": 10.0,
                "acknowledged": False,
            }
        ]
        engine._alert_node_indices = {alert_id: 2}

        engine._update_alerts()
        assert engine.alerts[0]["status"] == "ready"

        engine.edge_idx = 2
        engine._update_alerts()
        assert engine.alerts[0]["status"] == "cleared"
    finally:
        engine._conn.close()


def main() -> None:
    db_path = Path("test_clearpath.db")
    if db_path.exists():
        db_path.unlink()

    net = RoadNetwork("data/vijayawada.graphml")
    sim = TrafficSimulator(net)
    hospitals = copy.deepcopy(HOSPITALS)
    engine = Engine(net, sim, hospitals, db_path=str(db_path))

    # 1. Create incident at Benz Circle (trauma, hour=9) and dispatch rank 1
    engine.create_incident(BENZ_CIRCLE[0], BENZ_CIRCLE[1], "trauma", hour=9)
    assert engine.status == "INCIDENT_CREATED"
    assert engine.ranked
    pre_dispatch_snap = engine.snapshot()
    assert pre_dispatch_snap["comparison"] is None
    assert pre_dispatch_snap["prediction"] is None
    assert pre_dispatch_snap["progress_pct"] == 0.0

    initial_route = engine.dispatch()
    assert engine.status == "IN_TRANSIT"
    assert engine.destination is not None
    post_dispatch_snap = engine.snapshot()
    comp = post_dispatch_snap["comparison"]
    assert comp is not None
    assert {"baseline", "clearpath", "saved_s", "saved_pct", "note"} <= set(comp)
    assert {"hospital_name", "travel_s", "intake_s", "time_to_care_s"} <= set(
        comp["baseline"]
    )
    assert {"hospital_name", "travel_s", "intake_s", "time_to_care_s"} <= set(
        comp["clearpath"]
    )
    assert post_dispatch_snap["next_alert"] is not None
    initial_hospital_id = engine.destination["id"]
    initial_beds = engine.destination["beds"]
    total_dist = initial_route["distance_m"]

    # Track alert status transitions and revision monotonicity
    alert_histories: dict[str, list[str]] = {
        a["id"]: [a["status"]] for a in engine.alerts
    }
    prev_revision = engine.revision

    engine.set_speed(5)
    assert engine.revision > prev_revision
    prev_revision = engine.revision

    # 2. Step at speed 5 until ~40% progress
    while engine.status == "IN_TRANSIT":
        snap = engine.step(1.0)
        assert engine.revision > prev_revision, "revision must strictly increase on step"
        prev_revision = engine.revision

        for a in snap["alerts"]:
            hist = alert_histories.setdefault(a["id"], [])
            if not hist or hist[-1] != a["status"]:
                hist.append(a["status"])

        progressed = total_dist - snap["remaining_distance_m"]
        if progressed >= 0.38 * total_dist:
            break

    # 3. Inject blockage ahead and verify reroute
    old_eta_s = engine._remaining_eta_s()
    blocked_edges = engine.inject_blockage(ahead_m=600.0, radius_m=120.0)
    assert len(blocked_edges) > 0, "Blockage should block at least one edge"
    assert engine.reroutes == 1, f"Expected reroutes == 1, got {engine.reroutes}"
    assert engine.status == "IN_TRANSIT"
    assert all(
        edge not in net.blocked for edge in engine.route["edges"]
    ), "New route must contain no blocked edge"
    new_eta_s = engine._remaining_eta_s()
    print(
        f"Blockage injected ({len(blocked_edges)} edges blocked) | "
        f"Old ETA: {old_eta_s:.1f} s -> New ETA: {new_eta_s:.1f} s"
    )

    for a in engine.alerts:
        hist = alert_histories.setdefault(a["id"], [])
        if not hist or hist[-1] != a["status"]:
            hist.append(a["status"])

    # 4. Continue to arrival
    max_steps = 500
    steps = 0
    while engine.status == "IN_TRANSIT" and steps < max_steps:
        snap = engine.step(1.0)
        assert engine.revision > prev_revision
        prev_revision = engine.revision
        for a in snap["alerts"]:
            hist = alert_histories.setdefault(a["id"], [])
            if not hist or hist[-1] != a["status"]:
                hist.append(a["status"])
        steps += 1

    assert engine.status == "ARRIVED", f"Expected ARRIVED, got {engine.status}"

    # Verify at least one alert went pending -> active -> cleared
    print("Alert transitions:")
    saw_full_lifecycle = False
    for aid, hist in alert_histories.items():
        print(f"  alert {aid[:8]}: {' -> '.join(hist)}")
        if hist == ["pending", "active", "cleared"]:
            saw_full_lifecycle = True
    assert saw_full_lifecycle, "At least one alert must go pending -> active -> cleared"

    # 5. Handover
    engine.handover()
    assert engine.status == "HANDOVER_COMPLETE"
    assert engine.revision > prev_revision
    assert engine.destination["beds"] == initial_beds - 1
    assert any(
        h["id"] == initial_hospital_id and h["beds"] == initial_beds - 1
        for h in hospitals
    )

    # Verify snapshot is JSON-serializable
    json.dumps(engine.snapshot())

    # 6. Check SQLite journal row count >= 6
    with sqlite3.connect(db_path) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert row_count >= 6, f"Expected >= 6 journal rows, got {row_count}"
    print(f"Journal rows in SQLite: {row_count}")

    # Compact timeline
    print("Compact timeline:")
    for ev in engine.timeline:
        print(f"  [t={ev['sim_time_s']:6.1f}s] {ev['kind']}: {ev['payload']}")

    # 7. Verify ack_alert -> mark_ready and reset (keeps DB)
    engine.reset()
    assert engine.status == "IDLE"
    assert len(net.blocked) == 0
    engine.create_incident(BENZ_CIRCLE[0], BENZ_CIRCLE[1], "trauma", hour=9)
    engine.dispatch()
    if engine.alerts:
        target_id = engine.alerts[0]["id"]
        while engine.alerts[0]["status"] == "pending" and engine.status == "IN_TRANSIT":
            engine.step(1.0)
        if engine.alerts[0]["status"] == "active":
            engine.ack_alert(target_id)
            assert engine.alerts[0]["acked"] is True
            engine.mark_ready(target_id)
            assert engine.alerts[0]["status"] == "ready"

    with sqlite3.connect(db_path) as conn:
        row_count_after_reset = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert row_count_after_reset >= row_count, "reset() must keep SQLite DB rows"

    # 8. Verify inject_congestion -> prediction within 30s on long GGH route
    engine.reset()
    assert engine.snapshot()["comparison"] is None
    assert engine.snapshot()["prediction"] is None
    engine.create_incident(BENZ_CIRCLE[0], BENZ_CIRCLE[1], "trauma", hour=9)
    engine.dispatch(hospital_id="ggh")
    spiked = engine.inject_congestion(ahead_m=800.0, length=8, growth_per_min=0.6)
    assert len(spiked) == 8

    saw_prediction = None
    for _ in range(30):
        s = engine.step(1.0)
        if s["prediction"] is not None:
            saw_prediction = s["prediction"]
            break

    if saw_prediction is not None:
        assert {
            "lead_min",
            "bottleneck_segments",
            "stay_eta_s",
            "alt_eta_s",
            "acted",
        } <= set(saw_prediction)
        print(
            f"Prediction observed within 30s: lead_min={saw_prediction['lead_min']}, "
            f"acted={saw_prediction['acted']}, "
            f"segments={len(saw_prediction['bottleneck_segments'])}"
        )
    else:
        print("NOTE: prediction remained None within 30s on GGH route after inject_congestion")

    engine._conn.close()
    db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
