from __future__ import annotations

import asyncio
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import math

from backend.core.logger import get_logger
from backend.core.models import Side
from backend.storage.redis_store import RedisStore

logger = get_logger(__name__)


class MPPCalculator:
    """Market Price Protection (MPP) calculator ensuring no naked MKT orders."""

    def __init__(self, buffer_pct: float = 0.20, default_tick_size: float = 0.05) -> None:
        if buffer_pct <= 0.0 or buffer_pct > 5.0:
            raise ValueError("mpp_buffer_pct must be in (0, 5.0]")
        self.buffer_pct = buffer_pct
        self.default_tick_size = default_tick_size

    @staticmethod
    def round_to_tick(
        price: float,
        tick_size: float = 0.05,
        mode: str = "nearest",
    ) -> float:
        if tick_size <= 0:
            tick_size = 0.05
        d_price = Decimal(str(price))
        d_tick = Decimal(str(tick_size))
        ratio = d_price / d_tick
        if mode == "ceil":
            ticks = ratio.to_integral_value(rounding=ROUND_CEILING)
        elif mode == "floor":
            ticks = ratio.to_integral_value(rounding=ROUND_FLOOR)
        else:
            ticks = ratio.to_integral_value(rounding=ROUND_HALF_UP)
        aligned = float(ticks * d_tick)
        return max(tick_size, round(aligned, 4))

    def compute_marketable_limit(
        self,
        ltp: float,
        side: Side,
        tick_size: float | None = None,
        buffer_pct: float | None = None,
    ) -> float:
        if ltp <= 0.0 or math.isnan(ltp):
            raise ValueError(f"Invalid LTP for MPP calculation: {ltp}")
        buf = self.buffer_pct if buffer_pct is None else buffer_pct
        ts = tick_size or self.default_tick_size
        mult = (1.0 + buf / 100.0) if side == Side.BUY else (1.0 - buf / 100.0)
        raw_limit = max(ts, ltp * mult)
        mode = "ceil" if side == Side.BUY else "floor"
        return self.round_to_tick(raw_limit, tick_size=ts, mode=mode)


class TokenBucketRateLimiter:
    """SEBI-compliant hard 8.0 Orders-Per-Second token-bucket throttler."""

    BUCKET_KEY = "algo:rate_limit:orders_8ops"

    def __init__(
        self,
        redis_store: RedisStore,
        max_ops: float = 8.0,
    ) -> None:
        if max_ops <= 0.0 or max_ops > 9.5:
            raise ValueError("max_ops must be strictly capped in (0, 9.5] below SEBI 10 OPS limit")
        self._redis = redis_store
        self.max_ops = max_ops
        self._lock = asyncio.Lock()

    async def try_acquire(self, tokens: float = 1.0) -> tuple[bool, float]:
        async with self._lock:
            return await self._redis.acquire_rate_limit_token(
                bucket_key=self.BUCKET_KEY,
                capacity=self.max_ops,
                refill_rate=self.max_ops,
                requested=tokens,
            )

    async def acquire(self, tokens: float = 1.0, timeout_sec: float = 5.0) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec
        while True:
            allowed, wait_sec = await self.try_acquire(tokens)
            if allowed:
                return True
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning("rate_limiter_timeout", max_ops=self.max_ops)
                return False
            await asyncio.sleep(min(max(wait_sec, 0.005), remaining))
