from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import time
from typing import Any

import orjson

from backend.core.logger import get_logger
from backend.core.models import Instrument, OrderState, Position, Tick

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover
    aioredis = None  # type: ignore[assignment]

logger = get_logger(__name__)

# Atomic Redis Lua token bucket for strict 8 OPS SEBI compliance
_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now_us = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local data = redis.call('HMGET', key, 'tokens', 'last_us')
local tokens = tonumber(data[1])
local last_us = tonumber(data[2])

if tokens == nil then
    tokens = capacity
    last_us = now_us
else
    local elapsed_sec = math.max(0.0, (now_us - last_us) / 1000000.0)
    tokens = math.min(capacity, tokens + elapsed_sec * refill_rate)
    last_us = now_us
end

local allowed = 0
local wait_sec = 0.0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    wait_sec = (requested - tokens) / refill_rate
end

redis.call('HMSET', key, 'tokens', tokens, 'last_us', last_us)
redis.call('PEXPIRE', key, 10000)
return {allowed, tostring(tokens), tostring(wait_sec)}
"""


class RedisStore:
    """Sub-millisecond Redis state store with in-memory fallback for standalone tests."""

    KILL_SWITCH_KEY = "algo:kill_switch"
    KILL_SWITCH_CHANNEL = "algo:kill_switch:events"
    TICK_KEY_PREFIX = "algo:tick:"
    POSITIONS_KEY = "algo:positions"
    ORDERS_KEY = "algo:orders"
    SCRIP_BY_SYMBOL_KEY = "algo:scrip:by_symbol"
    SCRIP_BY_TOKEN_KEY = "algo:scrip:by_token"
    OPTCHAIN_KEY_PREFIX = "algo:optchain:"

    def __init__(
        self,
        redis_url: str = "redis://127.0.0.1:6379/0",
        tick_ttl_sec: int = 300,
    ) -> None:
        self._redis_url = redis_url
        self._tick_ttl_sec = tick_ttl_sec
        self._client: Any | None = None
        self._connected = False
        self._lua_sha: str | None = None

        # In-memory fallback structures
        self._mem_kill_switch: bool = False
        self._mem_kill_reason: str = ""
        self._mem_ticks: dict[str, bytes] = {}
        self._mem_positions: dict[str, bytes] = {}
        self._mem_orders: dict[str, bytes] = {}
        self._mem_scrip_sym: dict[str, bytes] = {}
        self._mem_scrip_tok: dict[str, bytes] = {}
        self._mem_optchains: dict[str, list[bytes]] = {}
        self._mem_subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        self._mem_tb_tokens: float | None = None
        self._mem_tb_last_us: int = 0
        self._mem_idempotency: dict[str, tuple[str, float]] = {}

    @property
    def is_redis_connected(self) -> bool:
        return self._connected and self._client is not None

    async def connect(self) -> None:
        if aioredis is None:
            logger.warning("redis_package_missing_using_memory_fallback")
            self._connected = False
            return
        try:
            client = aioredis.from_url(
                self._redis_url,
                decode_responses=False,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
                health_check_interval=15,
            )
            await client.ping()
            self._client = client
            self._lua_sha = await client.script_load(_TOKEN_BUCKET_LUA)
            self._connected = True
            logger.info("redis_connected", url=self._redis_url)
        except Exception as exc:
            logger.warning("redis_connect_failed_using_memory_fallback", error=str(exc))
            self._client = None
            self._connected = False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            self._connected = False

    # ------------------------------------------------------------------
    # Kill Switch & Pub/Sub
    # ------------------------------------------------------------------
    async def set_kill_switch(self, active: bool, reason: str = "") -> None:
        self._mem_kill_switch = active
        self._mem_kill_reason = reason
        payload = orjson.dumps(
            {"active": active, "reason": reason, "ts_ns": time.time_ns()}
        )
        if self._connected and self._client is not None:
            await self._client.set(self.KILL_SWITCH_KEY, payload)
            await self._client.publish(self.KILL_SWITCH_CHANNEL, payload)
        else:
            event = {"active": active, "reason": reason, "ts_ns": time.time_ns()}
            for q in self._mem_subscribers:
                q.put_nowait(event)

    async def is_kill_switch_active(self) -> tuple[bool, str]:
        if self._connected and self._client is not None:
            raw = await self._client.get(self.KILL_SWITCH_KEY)
            if not raw:
                return False, ""
            data = orjson.loads(raw)
            return bool(data.get("active", False)), str(data.get("reason", ""))
        return self._mem_kill_switch, self._mem_kill_reason

    async def subscribe_kill_switch(self) -> AsyncIterator[dict[str, Any]]:
        if self._connected and self._client is not None:
            pubsub = self._client.pubsub()
            await pubsub.subscribe(self.KILL_SWITCH_CHANNEL)
            try:
                async for msg in pubsub.listen():
                    if msg.get("type") == "message":
                        yield orjson.loads(msg["data"])
            finally:
                await pubsub.unsubscribe(self.KILL_SWITCH_CHANNEL)
                await pubsub.aclose()
        else:
            q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self._mem_subscribers.append(q)
            try:
                while True:
                    yield await q.get()
            finally:
                self._mem_subscribers.remove(q)

    # ------------------------------------------------------------------
    # Tick Cache
    # ------------------------------------------------------------------
    async def set_tick(self, tick: Tick) -> None:
        payload = orjson.dumps(
            {
                "token": tick.token,
                "symbol": tick.symbol,
                "exchange": tick.exchange.value,
                "ltp": tick.ltp,
                "ltq": tick.ltq,
                "volume": tick.volume,
                "oi": tick.oi,
                "bid": tick.bid,
                "ask": tick.ask,
                "bid_qty": tick.bid_qty,
                "ask_qty": tick.ask_qty,
                "atp": tick.atp,
                "exchange_ts_ns": tick.exchange_ts_ns,
                "recv_ts_ns": tick.recv_ts_ns,
            }
        )
        key = f"{self.TICK_KEY_PREFIX}{tick.token}"
        if self._connected and self._client is not None:
            await self._client.set(key, payload, ex=self._tick_ttl_sec)
        else:
            self._mem_ticks[key] = payload

    async def get_tick(self, token: str) -> dict[str, Any] | None:
        key = f"{self.TICK_KEY_PREFIX}{token}"
        if self._connected and self._client is not None:
            raw = await self._client.get(key)
        else:
            raw = self._mem_ticks.get(key)
        if not raw:
            return None
        return orjson.loads(raw)

    # ------------------------------------------------------------------
    # Scrip Master Cache
    # ------------------------------------------------------------------
    @staticmethod
    def _encode_instrument(inst: Instrument) -> bytes:
        return orjson.dumps(
            {
                "exchange": inst.exchange.value,
                "token": inst.token,
                "symbol": inst.symbol,
                "trading_symbol": inst.trading_symbol,
                "instrument_type": inst.instrument_type,
                "lot_size": inst.lot_size,
                "tick_size": inst.tick_size,
                "freeze_qty": inst.freeze_qty,
                "expiry": inst.expiry,
                "strike": inst.strike,
                "option_type": inst.option_type,
                "underlying": inst.underlying,
            }
        )

    @staticmethod
    def _decode_instrument(raw: bytes) -> Instrument:
        from backend.core.models import Exchange

        d = orjson.loads(raw)
        return Instrument(
            exchange=Exchange(d["exchange"]),
            token=d["token"],
            symbol=d["symbol"],
            trading_symbol=d["trading_symbol"],
            instrument_type=d["instrument_type"],
            lot_size=int(d["lot_size"]),
            tick_size=float(d["tick_size"]),
            freeze_qty=int(d["freeze_qty"]),
            expiry=d.get("expiry"),
            strike=float(d.get("strike", 0.0)),
            option_type=d.get("option_type"),
            underlying=d.get("underlying", ""),
        )

    async def set_scrip_bulk(self, instruments: list[Instrument]) -> None:
        if not instruments:
            return
        by_sym: dict[str, bytes] = {}
        by_tok: dict[str, bytes] = {}
        optchains: dict[str, list[bytes]] = {}

        for inst in instruments:
            encoded = self._encode_instrument(inst)
            sym_key = f"{inst.exchange.value}:{inst.trading_symbol}"
            tok_key = f"{inst.exchange.value}:{inst.token}"
            by_sym[sym_key] = encoded
            by_sym.setdefault(inst.trading_symbol, encoded)
            by_sym.setdefault(inst.symbol, encoded)
            by_tok[tok_key] = encoded
            by_tok.setdefault(inst.token, encoded)

            if inst.option_type in {"CE", "PE"} and inst.underlying and inst.expiry:
                chain_key = f"{self.OPTCHAIN_KEY_PREFIX}{inst.underlying}:{inst.expiry}"
                optchains.setdefault(chain_key, []).append(encoded)

        if self._connected and self._client is not None:
            pipe = self._client.pipeline(transaction=False)
            pipe.delete(self.SCRIP_BY_SYMBOL_KEY, self.SCRIP_BY_TOKEN_KEY)
            pipe.hset(self.SCRIP_BY_SYMBOL_KEY, mapping=by_sym)
            pipe.hset(self.SCRIP_BY_TOKEN_KEY, mapping=by_tok)
            for ckey, items in optchains.items():
                pipe.delete(ckey)
                pipe.rpush(ckey, *items)
            await pipe.execute()
        else:
            self._mem_scrip_sym = by_sym
            self._mem_scrip_tok = by_tok
            self._mem_optchains = optchains

    async def get_instrument_by_symbol(self, symbol_or_key: str) -> Instrument | None:
        if self._connected and self._client is not None:
            raw = await self._client.hget(self.SCRIP_BY_SYMBOL_KEY, symbol_or_key)
        else:
            raw = self._mem_scrip_sym.get(symbol_or_key)
        return self._decode_instrument(raw) if raw else None

    async def get_instrument_by_token(self, token_or_key: str) -> Instrument | None:
        if self._connected and self._client is not None:
            raw = await self._client.hget(self.SCRIP_BY_TOKEN_KEY, token_or_key)
        else:
            raw = self._mem_scrip_tok.get(token_or_key)
        return self._decode_instrument(raw) if raw else None

    async def get_option_chain(self, underlying: str, expiry: str) -> list[Instrument]:
        ckey = f"{self.OPTCHAIN_KEY_PREFIX}{underlying}:{expiry}"
        if self._connected and self._client is not None:
            raw_list = await self._client.lrange(ckey, 0, -1)
        else:
            raw_list = self._mem_optchains.get(ckey, [])
        return [self._decode_instrument(item) for item in raw_list]

    # ------------------------------------------------------------------
    # Active Positions & Orders Snapshot
    # ------------------------------------------------------------------
    async def set_position(self, pos: Position) -> None:
        payload = orjson.dumps(
            {
                "symbol": pos.symbol,
                "token": pos.token,
                "exchange": pos.exchange.value,
                "product": pos.product.value,
                "side": pos.side.value,
                "quantity": pos.quantity,
                "avg_entry_price": pos.avg_entry_price,
                "ltp": pos.ltp,
                "unrealized_pnl": pos.unrealized_pnl,
                "realized_pnl": pos.realized_pnl,
                "stop_loss": pos.stop_loss,
                "target": pos.target,
                "breakeven_armed": pos.breakeven_armed,
                "trailing_active": pos.trailing_active,
                "strategy_id": pos.strategy_id,
                "updated_ts_ns": pos.updated_ts_ns,
            }
        )
        if self._connected and self._client is not None:
            if pos.quantity == 0:
                await self._client.hdel(self.POSITIONS_KEY, pos.symbol)
            else:
                await self._client.hset(self.POSITIONS_KEY, pos.symbol, payload)
        else:
            if pos.quantity == 0:
                self._mem_positions.pop(pos.symbol, None)
            else:
                self._mem_positions[pos.symbol] = payload

    async def get_all_positions(self) -> dict[str, dict[str, Any]]:
        if self._connected and self._client is not None:
            raw_map = await self._client.hgetall(self.POSITIONS_KEY)
            return {k.decode(): orjson.loads(v) for k, v in raw_map.items()}
        return {k: orjson.loads(v) for k, v in self._mem_positions.items()}

    async def set_order(self, order: OrderState) -> None:
        payload = orjson.dumps(
            {
                "client_order_id": order.client_order_id,
                "broker_order_id": order.broker_order_id,
                "symbol": order.request.symbol,
                "side": order.request.side.value,
                "quantity": order.request.quantity,
                "price": order.request.price,
                "status": order.status.value,
                "filled_qty": order.filled_qty,
                "pending_qty": order.pending_qty,
                "avg_fill_price": order.avg_fill_price,
                "rejection_reason": order.rejection_reason,
                "last_update_ns": order.last_update_ns,
            }
        )
        if self._connected and self._client is not None:
            await self._client.hset(self.ORDERS_KEY, order.client_order_id, payload)
        else:
            self._mem_orders[order.client_order_id] = payload

    # ------------------------------------------------------------------
    # Distributed Token Bucket Rate Limiter (8 OPS)
    # ------------------------------------------------------------------
    async def acquire_rate_limit_token(
        self,
        bucket_key: str,
        capacity: float,
        refill_rate: float,
        requested: float = 1.0,
    ) -> tuple[bool, float]:
        now_us = time.time_ns() // 1_000
        if self._connected and self._client is not None and self._lua_sha:
            res = await self._client.evalsha(
                self._lua_sha,
                1,
                bucket_key,
                str(capacity),
                str(refill_rate),
                str(now_us),
                str(requested),
            )
            allowed = int(res[0]) == 1
            wait_sec = float(res[2])
            return allowed, wait_sec

        # In-memory atomic fallback (single-process asyncio safe)
        if self._mem_tb_tokens is None:
            self._mem_tb_tokens = capacity
            self._mem_tb_last_us = now_us
        else:
            elapsed_sec = max(0.0, (now_us - self._mem_tb_last_us) / 1_000_000.0)
            self._mem_tb_tokens = min(
                capacity, self._mem_tb_tokens + elapsed_sec * refill_rate
            )
            self._mem_tb_last_us = now_us

        if self._mem_tb_tokens >= requested:
            self._mem_tb_tokens -= requested
            return True, 0.0
        wait_sec = (requested - self._mem_tb_tokens) / refill_rate
        return False, wait_sec

    # ------------------------------------------------------------------
    # Idempotent Order Claim (Prevents duplicate retries)
    # ------------------------------------------------------------------
    async def claim_idempotency_key(
        self,
        key: str,
        order_id: str,
        ttl_sec: int = 86400,
    ) -> str | None:
        """Atomically claim an idempotency key. Returns None if claimed, else prior order_id."""
        redis_key = f"algo:idem:{key}"
        if self._connected and self._client is not None:
            claimed = await self._client.set(redis_key, order_id, ex=ttl_sec, nx=True)
            if claimed:
                return None
            existing = await self._client.get(redis_key)
            return existing.decode() if isinstance(existing, bytes) else (existing or order_id)

        now = time.monotonic()
        prior = self._mem_idempotency.get(key)
        if prior is not None and prior[1] > now:
            return prior[0]
        self._mem_idempotency[key] = (order_id, now + ttl_sec)
        return None
