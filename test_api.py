"""API and WebSocket integration tests for server.py using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import server


def test_frontend_mutating_endpoints_use_post() -> None:
    html = (Path(__file__).parent / "static" / "index.html").read_text()
    post_calls = (
        'api("POST", "/api/reset", {})',
        'api("POST", `/api/alerts/${encodeURIComponent(button.dataset.ack)}/ack`, {})',
        'api("POST", `/api/alerts/${encodeURIComponent(button.dataset.ready)}/ready`, {})',
        'api("POST", "/api/handover", {})',
    )
    assert all(call in html for call in post_calls)
    assert html.count("/api/reset") == 1
    assert html.count("/ack") == 1
    assert html.count("/ready") == 1
    assert html.count("/api/handover") == 1


def test_police_alert_actions_and_status_errors() -> None:
    with TestClient(server.app) as client:
        client.post("/api/reset", headers={"X-Demo-Role": "dispatch"})
        server.engine.alerts = [
            {
                "id": "active-acked",
                "node": "100",
                "lat": 16.5,
                "lon": 80.6,
                "status": "active",
                "eta_to_junction_s": 30,
                "acknowledged": False,
                "acked": False,
            },
            {
                "id": "active-unacked",
                "node": "200",
                "lat": 16.51,
                "lon": 80.61,
                "status": "active",
                "eta_to_junction_s": 40,
                "acknowledged": False,
                "acked": False,
            },
            {
                "id": "cleared-alert",
                "node": "300",
                "lat": 16.52,
                "lon": 80.62,
                "status": "cleared",
                "eta_to_junction_s": 0,
                "acknowledged": False,
                "acked": False,
            },
        ]
        police = {"X-Demo-Role": "police"}

        ack = client.post("/api/alerts/active-acked/ack", headers=police)
        assert ack.status_code == 200
        assert next(a for a in ack.json()["alerts"] if a["id"] == "active-acked")["acknowledged"] is True
        ack_again = client.post("/api/alerts/active-acked/ack", headers=police)
        assert ack_again.status_code == 200
        assert sum(event["kind"] == "alert_acknowledged" for event in server.engine.timeline) == 1

        ready = client.post("/api/alerts/active-acked/ready", headers=police)
        assert ready.status_code == 200
        assert next(a for a in ready.json()["alerts"] if a["id"] == "active-acked")["status"] == "ready"
        assert client.post("/api/alerts/active-acked/ready", headers=police).status_code == 200
        assert sum(event["kind"] == "alert_ready" for event in server.engine.timeline) == 1

        ready_without_ack = client.post("/api/alerts/active-unacked/ready", headers=police)
        assert ready_without_ack.status_code == 200
        unacked_alert = next(a for a in ready_without_ack.json()["alerts"] if a["id"] == "active-unacked")
        assert unacked_alert["status"] == "ready"
        assert unacked_alert["acknowledged"] is False

        for action in ("ack", "ready"):
            cleared = client.post(f"/api/alerts/cleared-alert/{action}", headers=police)
            assert cleared.status_code == 409
            assert cleared.json() == {"error": "Alert already cleared"}
        unknown = client.post("/api/alerts/unknown-alert/ack", headers=police)
        assert unknown.status_code == 404
        assert unknown.json() == {"error": "Unknown alert id: unknown-alert"}
        forbidden = client.post(
            "/api/alerts/active-acked/ack", headers={"X-Demo-Role": "dispatch"}
        )
        assert forbidden.status_code == 403
        client.post("/api/reset", headers={"X-Demo-Role": "dispatch"})


def main() -> None:
    with TestClient(server.app) as client:
        # Reset before testing
        res = client.post("/api/reset", headers={"X-Demo-Role": "dispatch"})
        assert res.status_code == 200

        # 1. GET endpoints need no role
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "ClearPath EMS" in root_res.text

        graph_res = client.get("/api/graph")
        assert graph_res.status_code == 200
        graph_data = graph_res.json()
        assert 0 < len(graph_data["segments"]) <= 6000

        hosp_res = client.get("/api/hospitals")
        assert hosp_res.status_code == 200
        assert len(hosp_res.json()["hospitals"]) == 4

        # 2. 401 with missing or unknown role
        r_no_role = client.post(
            "/api/incidents",
            json={"lat": 16.50565, "lon": 80.64855, "category": "trauma", "hour": 9},
        )
        assert r_no_role.status_code == 401
        assert "error" in r_no_role.json()

        r_bad_role = client.post(
            "/api/dispatch", headers={"X-Demo-Role": "unknown_role"}
        )
        assert r_bad_role.status_code == 401
        assert "error" in r_bad_role.json()

        # 3. 403 for ambulance calling dispatch, and hospital creating an incident
        r_amb_dispatch = client.post(
            "/api/dispatch", headers={"X-Demo-Role": "ambulance"}
        )
        assert r_amb_dispatch.status_code == 403
        assert "error" in r_amb_dispatch.json()

        r_hosp_incident = client.post(
            "/api/incidents",
            headers={"X-Demo-Role": "hospital"},
            json={"lat": 16.50565, "lon": 80.64855, "category": "trauma", "hour": 9},
        )
        assert r_hosp_incident.status_code == 403
        assert "error" in r_hosp_incident.json()

        r_police_cong = client.post(
            "/api/inject/congestion", headers={"X-Demo-Role": "police"}
        )
        assert r_police_cong.status_code == 403
        assert "error" in r_police_cong.json()

        # 4. WebSocket connect receives initial state message
        with client.websocket_connect("/ws") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"
            assert init_msg["data"]["status"] == "IDLE"

        # 5. Full flow: create -> dispatch -> speed 5 -> step until ARRIVED -> handover
        r_inc = client.post(
            "/api/incidents",
            headers={"X-Demo-Role": "dispatch"},
            json={"lat": 16.50565, "lon": 80.64855, "category": "trauma", "hour": 9},
        )
        assert r_inc.status_code == 200
        assert r_inc.json()["status"] == "INCIDENT_CREATED"
        assert r_inc.json()["comparison"] is None

        r_disp = client.post("/api/dispatch", headers={"X-Demo-Role": "dispatch"})
        assert r_disp.status_code == 200
        disp_snap = r_disp.json()
        assert disp_snap["status"] == "IN_TRANSIT"
        assert disp_snap["comparison"] is not None
        assert {"baseline", "clearpath", "saved_s", "saved_pct", "note"} <= set(
            disp_snap["comparison"]
        )
        assert "next_alert" in disp_snap
        assert "progress_pct" in disp_snap

        r_cong = client.post(
            "/api/inject/congestion",
            headers={"X-Demo-Role": "dispatch"},
            json={"ahead_m": 800, "length": 8, "growth_per_min": 0.6},
        )
        assert r_cong.status_code == 200
        assert r_cong.json()["spiked_count"] > 0

        r_spd = client.post(
            "/api/speed",
            headers={"X-Demo-Role": "dispatch"},
            json={"speed": 5},
        )
        assert r_spd.status_code == 200
        assert r_spd.json()["speed"] == 5

        # Handover before arrival must return 409
        r_early_handover = client.post(
            "/api/handover", headers={"X-Demo-Role": "hospital"}
        )
        assert r_early_handover.status_code == 409
        assert "error" in r_early_handover.json()

        # Step engine directly until ARRIVED (and test police ack/ready on an active alert)
        ack_done = False
        steps = 0
        while server.engine.status == "IN_TRANSIT" and steps < 500:
            snap = server.engine.step(1.0)
            if not ack_done:
                active_alerts = [a for a in snap["alerts"] if a["status"] == "active"]
                if active_alerts:
                    aid = active_alerts[0]["id"]
                    r_ack = client.post(
                        f"/api/alerts/{aid}/ack",
                        headers={"X-Demo-Role": "police"},
                    )
                    assert r_ack.status_code == 200
                    r_ready = client.post(
                        f"/api/alerts/{aid}/ready",
                        headers={"X-Demo-Role": "police"},
                    )
                    assert r_ready.status_code == 200
                    ack_done = True
            steps += 1

        assert server.engine.status == "ARRIVED"

        r_handover = client.post(
            "/api/handover", headers={"X-Demo-Role": "hospital"}
        )
        assert r_handover.status_code == 200
        assert r_handover.json()["status"] == "HANDOVER_COMPLETE"

        # Events endpoint returns journal rows
        ev_res = client.get("/api/events")
        assert ev_res.status_code == 200
        assert len(ev_res.json()["events"]) >= 5

        # Reset back to clean state
        client.post("/api/reset", headers={"X-Demo-Role": "dispatch"})
        print("All API and WebSocket tests passed!")


if __name__ == "__main__":
    main()
