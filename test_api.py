"""API and WebSocket integration tests for server.py using FastAPI TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

import server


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

        r_disp = client.post("/api/dispatch", headers={"X-Demo-Role": "dispatch"})
        assert r_disp.status_code == 200
        assert r_disp.json()["status"] == "IN_TRANSIT"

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
