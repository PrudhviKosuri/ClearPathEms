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

    initial_route = engine.dispatch()
    assert engine.status == "IN_TRANSIT"
    assert engine.destination is not None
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

    engine._conn.close()
    db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
