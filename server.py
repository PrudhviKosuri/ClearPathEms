"""FastAPI server, REST API, WebSocket state broadcaster, and 1s simulation loop."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

from fastapi import Depends, FastAPI, Header, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import Engine
from hospitals import HOSPITALS, rank_hospitals, set_beds
from network import RoadNetwork
from traffic import TrafficSimulator

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

VALID_ROLES = {"dispatch", "ambulance", "police", "hospital"}


class ApiError(Exception):
    """Structured API error rendered as JSON {'error': message}."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(message)


# Singletons initialized once so both uvicorn and TestClient share the same engine.
network = RoadNetwork(str(BASE_DIR / "data" / "vijayawada.graphml"))
traffic = TrafficSimulator(network)
engine = Engine(network, traffic, HOSPITALS, db_path=str(BASE_DIR / "clearpath.db"))
engine_lock = asyncio.Lock()
ws_clients: set[WebSocket] = set()


def _build_thinned_graph_segments(max_segments: int = 6000) -> list[list[list[float]]]:
    """Build a simplified list of unique [[lat, lon], [lat, lon]] segments <= max_segments."""
    major_tags = {"primary", "secondary", "trunk", "tertiary", "primary_link", "secondary_link"}
    major_segments: list[list[list[float]]] = []
    minor_segments: list[list[list[float]]] = []
    seen_undirected: set[tuple[Any, Any]] = set()

    for u, v, data in network.G.edges(data=True):
        key = (u, v) if str(u) <= str(v) else (v, u)
        if key in seen_undirected:
            continue
        seen_undirected.add(key)

        u_lat, u_lon = network.coords[u]
        v_lat, v_lon = network.coords[v]
        seg = [[u_lat, u_lon], [v_lat, v_lon]]

        hw = data.get("highway")
        items = hw if isinstance(hw, list) else [hw]
        if any(item in major_tags for item in items):
            major_segments.append(seg)
        else:
            minor_segments.append(seg)

    remaining_budget = max(0, max_segments - len(major_segments))
    if len(minor_segments) <= remaining_budget:
        return major_segments + minor_segments
    if remaining_budget == 0:
        step = max(1, math.ceil(len(major_segments) / max_segments))
        return major_segments[::step][:max_segments]

    step = max(1, math.ceil(len(minor_segments) / remaining_budget))
    return major_segments + minor_segments[::step][:remaining_budget]


GRAPH_SEGMENTS = _build_thinned_graph_segments(max_segments=6000)


async def broadcast_snapshot(snapshot: dict[str, Any]) -> None:
    """Broadcast a state snapshot to all connected WebSocket clients."""
    if not ws_clients:
        return
    message = {"type": "state", "data": snapshot}
    dead: list[WebSocket] = []
    for client in list(ws_clients):
        try:
            await client.send_json(message)
        except Exception:
            dead.append(client)
    for client in dead:
        ws_clients.discard(client)


async def _simulation_loop() -> None:
    """Advance simulation by 1.0s every real-time second while IN_TRANSIT."""
    while True:
        await asyncio.sleep(1.0)
        snapshot_to_send: dict[str, Any] | None = None
        async with engine_lock:
            if engine.status == "IN_TRANSIT":
                snapshot_to_send = engine.step(1.0)
        if snapshot_to_send is not None:
            await broadcast_snapshot(snapshot_to_send)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage background simulation ticker lifecycle."""
    task = asyncio.create_task(_simulation_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="ClearPath EMS", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(ApiError)
async def _handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})


@app.exception_handler(RequestValidationError)
async def _handle_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(exc)})


def require_role(*allowed_roles: str):
    """FastAPI dependency enforcing X-Demo-Role authentication (401) and RBAC (403)."""

    async def _guard(
        x_demo_role: str | None = Header(default=None, alias="X-Demo-Role"),
    ) -> str:
        if not x_demo_role or x_demo_role not in VALID_ROLES:
            raise ApiError(401, "Missing or unknown X-Demo-Role header")
        if x_demo_role not in allowed_roles:
            raise ApiError(
                403, f"Role '{x_demo_role}' is not permitted for this action"
            )
        return x_demo_role

    return Depends(_guard)


class IncidentRequest(BaseModel):
    lat: float
    lon: float
    category: str = "trauma"
    hour: float = 9.0


class DispatchRequest(BaseModel):
    hospital_id: str | None = None


class BlockageRequest(BaseModel):
    ahead_m: float = 600.0
    radius_m: float = 120.0


class CongestionRequest(BaseModel):
    ahead_m: float = 800.0
    length: int = 8
    growth_per_min: float = 0.6


class SpeedRequest(BaseModel):
    speed: int


class BedsRequest(BaseModel):
    beds: int = Field(ge=0)


class LookaheadRequest(BaseModel):
    enabled: bool


@app.get("/")
async def index() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    """Return the current engine snapshot."""
    async with engine_lock:
        return engine.snapshot()


@app.get("/api/hospitals")
async def get_hospitals() -> dict[str, Any]:
    """Return all hospitals with current beds and readiness."""
    async with engine_lock:
        return {"hospitals": [dict(h) for h in engine.hospitals]}


@app.get("/api/events")
async def get_events() -> dict[str, Any]:
    """Return the last 50 rows from the SQLite events journal."""
    async with engine_lock:
        conn = sqlite3.connect(engine.db_path)
        try:
            rows = conn.execute(
                "SELECT id, at, kind, payload, sim_time_s "
                "FROM events ORDER BY rowid DESC LIMIT 50"
            ).fetchall()
        finally:
            conn.close()

    events = [
        {
            "id": row[0],
            "at": row[1],
            "kind": row[2],
            "payload": json.loads(row[3]) if row[3] else {},
            "sim_time_s": row[4],
        }
        for row in reversed(rows)
    ]
    return {"events": events}


@app.get("/api/graph")
async def get_graph() -> dict[str, Any]:
    """Return thinned road segments [[lat, lon], [lat, lon]] for offline map rendering."""
    return {"segments": GRAPH_SEGMENTS, "count": len(GRAPH_SEGMENTS)}


@app.post("/api/incidents")
async def create_incident(
    body: IncidentRequest,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    async with engine_lock:
        engine.create_incident(body.lat, body.lon, body.category, hour=body.hour)
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/dispatch")
async def dispatch_ambulance(
    body: DispatchRequest | None = None,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    hospital_id = body.hospital_id if body is not None else None
    async with engine_lock:
        try:
            engine.dispatch(hospital_id=hospital_id)
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/inject/blockage")
async def inject_blockage(
    body: BlockageRequest | None = None,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    ahead_m = body.ahead_m if body is not None else 600.0
    radius_m = body.radius_m if body is not None else 120.0
    async with engine_lock:
        try:
            blocked = engine.inject_blockage(ahead_m=ahead_m, radius_m=radius_m)
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return {"blocked_count": len(blocked), "snapshot": snap}


@app.post("/api/inject/congestion")
async def inject_congestion(
    body: CongestionRequest | None = None,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    ahead_m = body.ahead_m if body is not None else 800.0
    length = body.length if body is not None else 8
    growth_per_min = body.growth_per_min if body is not None else 0.6
    async with engine_lock:
        try:
            spiked = engine.inject_congestion(
                ahead_m=ahead_m, length=length, growth_per_min=growth_per_min
            )
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return {"spiked_count": len(spiked), "snapshot": snap}


@app.post("/api/speed")
async def set_speed(
    body: SpeedRequest,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    async with engine_lock:
        try:
            engine.set_speed(body.speed)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/lookahead")
async def set_lookahead(
    body: LookaheadRequest,
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    async with engine_lock:
        engine.lookahead_enabled = bool(body.enabled)
        engine.revision += 1
        engine._log_event("lookahead_toggled", {"enabled": engine.lookahead_enabled})
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/alerts/{alert_id}/ack")
async def ack_alert(
    alert_id: str,
    _role: str = require_role("police"),
) -> dict[str, Any]:
    async with engine_lock:
        try:
            engine.ack_alert(alert_id)
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        except KeyError as exc:
            raise ApiError(404, str(exc.args[0])) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/alerts/{alert_id}/ready")
async def ready_alert(
    alert_id: str,
    _role: str = require_role("police"),
) -> dict[str, Any]:
    async with engine_lock:
        try:
            engine.mark_ready(alert_id)
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        except KeyError as exc:
            raise ApiError(404, str(exc.args[0])) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/hospitals/{hospital_id}/beds")
async def update_hospital_beds(
    hospital_id: str,
    body: BedsRequest,
    _role: str = require_role("hospital"),
) -> dict[str, Any]:
    async with engine_lock:
        try:
            set_beds(engine.hospitals, hospital_id, body.beds)
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc
        if engine.incident is not None:
            engine.ranked = rank_hospitals(
                engine.network,
                (engine.incident["lat"], engine.incident["lon"]),
                engine.incident["category"],
                hospitals=engine.hospitals,
            )
        engine.revision += 1
        engine._log_event(
            "beds_updated", {"hospital_id": hospital_id, "beds": body.beds}
        )
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/handover")
async def handover(
    _role: str = require_role("hospital"),
) -> dict[str, Any]:
    async with engine_lock:
        try:
            engine.handover()
        except ValueError as exc:
            raise ApiError(409, str(exc)) from exc
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.post("/api/reset")
async def reset_simulation(
    _role: str = require_role("dispatch"),
) -> dict[str, Any]:
    async with engine_lock:
        engine.reset()
        snap = engine.snapshot()
    await broadcast_snapshot(snap)
    return snap


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Send initial state snapshot on connect and keep connection alive for broadcasts."""
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        async with engine_lock:
            initial_snap = engine.snapshot()
        await websocket.send_json({"type": "state", "data": initial_snap})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        ws_clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
