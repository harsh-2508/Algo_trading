from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import orjson
from pydantic import BaseModel

from backend.core.logger import get_logger

logger = get_logger(__name__)


class KillSwitchPayload(BaseModel):
    active: bool
    reason: str = "MANUAL_OPERATOR_TRIGGER"


class StrategyTogglePayload(BaseModel):
    enabled: bool


def create_app(engine_ctx: Any) -> FastAPI:
    """Create FastAPI control plane & WebSocket telemetry server."""
    app = FastAPI(
        title="Kotak Neo Ultra-Low-Latency Algo Control Plane",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=engine_ctx.settings.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _verify_auth(authorization: str = Header(default="")) -> None:
        token = engine_ctx.settings.api_auth_token
        if not token or token == "dev-token":
            return
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": engine_ctx.settings.trading_mode,
            "phase": engine_ctx.clock.current_phase().value,
            "verified_ip": engine_ctx.verified_ip,
            "redis_connected": engine_ctx.redis_store.is_redis_connected,
            "tsdb_connected": engine_ctx.tsdb_writer.is_connected,
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return await engine_ctx.snapshot_state()

    @app.get("/api/positions")
    async def get_positions() -> list[dict[str, Any]]:
        return engine_ctx.serialized_positions()

    @app.get("/api/orders")
    async def get_orders() -> list[dict[str, Any]]:
        return engine_ctx.serialized_orders()

    @app.get("/api/signals")
    async def get_signals() -> list[dict[str, Any]]:
        return list(engine_ctx.recent_signals)

    @app.get("/api/latency")
    async def get_latency() -> dict[str, Any]:
        return engine_ctx.profiler.summary()

    @app.get("/api/bars/{symbol}")
    async def get_bars(symbol: str, timeframe_sec: int = 300) -> list[dict[str, Any]]:
        buf = engine_ctx.bars_mgr.get_buffer(symbol, timeframe_sec)
        if buf is None:
            return []
        arr = buf.to_arrays()
        n = arr["close"].shape[0]
        return [
            {
                "time": int(arr["timestamps_ns"][i] // 1_000_000_000),
                "open": float(arr["open"][i]),
                "high": float(arr["high"][i]),
                "low": float(arr["low"][i]),
                "close": float(arr["close"][i]),
                "volume": float(arr["volume"][i]),
                "vwap": float(arr["vwap"][i]),
            }
            for i in range(n)
        ]

    @app.post("/api/kill-switch", dependencies=[Depends(_verify_auth)])
    async def toggle_kill_switch(payload: KillSwitchPayload) -> dict[str, Any]:
        if payload.active:
            await engine_ctx.risk_firewall.trigger_kill_switch(payload.reason)
            await engine_ctx.telegram.send(f"🚨 KILL SWITCH ACTIVATED: {payload.reason}")
        else:
            await engine_ctx.risk_firewall.reset_kill_switch()
            await engine_ctx.telegram.send("🟢 Kill Switch reset by operator")
        return {"kill_switch": payload.active, "reason": payload.reason}

    @app.post("/api/square-off", dependencies=[Depends(_verify_auth)])
    async def square_off_all() -> dict[str, Any]:
        count = await engine_ctx.trailing_stop.flatten_all_positions(
            positions=engine_ctx.positions,
            instruments=engine_ctx.instruments,
            latest_ticks=engine_ctx.latest_ticks,
            reason="API_MANUAL_SQUARE_OFF",
        )
        return {"flattened_positions": count}

    @app.post("/api/strategies/{strategy_id}/toggle", dependencies=[Depends(_verify_auth)])
    async def toggle_strategy(
        strategy_id: str, payload: StrategyTogglePayload
    ) -> dict[str, Any]:
        for strat in engine_ctx.strategies:
            if strat.strategy_id == strategy_id:
                strat.enabled = payload.enabled
                return {"strategy_id": strategy_id, "enabled": strat.enabled}
        raise HTTPException(status_code=404, detail="Strategy not found")

    @app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                snapshot = await engine_ctx.snapshot_state()
                await websocket.send_bytes(orjson.dumps(snapshot))
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("ws_telemetry_closed", error=str(exc))

    return app
