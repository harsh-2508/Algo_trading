from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import orjson

from backend.core.logger import get_logger
from backend.core.models import Bar, LatencyMetric, OrderState, Tick

try:
    import asyncpg
except ImportError:  # pragma: no cover
    asyncpg = None  # type: ignore[assignment]

logger = get_logger(__name__)


class TSDBWriter:
    """Off-hot-path batched PostgreSQL/TimescaleDB writer using asyncpg COPY."""

    def __init__(
        self,
        dsn: str,
        batch_size: int = 500,
        flush_interval_ms: int = 250,
    ) -> None:
        self._dsn = dsn
        self._batch_size = batch_size
        self._flush_interval_sec = flush_interval_ms / 1000.0
        self._pool: Any | None = None
        self._connected = False
        self._running = False
        self._task: asyncio.Task[None] | None = None

        self._tick_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=50_000)
        self._bar_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=10_000)
        self._audit_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=10_000)
        self._latency_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=20_000)
        self._trade_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(maxsize=5_000)

    @property
    def is_connected(self) -> bool:
        return self._connected and self._pool is not None

    async def start(self) -> None:
        if asyncpg is None:
            logger.warning("asyncpg_missing_tsdb_disabled")
        else:
            try:
                self._pool = await asyncpg.create_pool(
                    dsn=self._dsn,
                    min_size=1,
                    max_size=6,
                    command_timeout=5.0,
                )
                self._connected = True
                logger.info("tsdb_pool_connected")
            except Exception as exc:
                logger.warning("tsdb_connect_failed_running_without_db", error=str(exc))
                self._pool = None
                self._connected = False

        self._running = True
        self._task = asyncio.create_task(self._flush_loop(), name="tsdb-flush-loop")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self.flush_all()
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._connected = False

    @staticmethod
    def _dt(ts_ns: int) -> datetime:
        return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)

    def enqueue_tick(self, tick: Tick) -> None:
        if not self._running:
            return
        row = (
            self._dt(tick.recv_ts_ns),
            tick.symbol,
            tick.token,
            tick.exchange.value,
            tick.ltp,
            tick.ltq,
            tick.volume,
            tick.oi,
            tick.bid,
            tick.ask,
            tick.atp,
            tick.recv_ts_ns,
        )
        try:
            self._tick_queue.put_nowait(row)
        except asyncio.QueueFull:
            pass

    def enqueue_bar(self, bar: Bar) -> None:
        if not self._running:
            return
        row = (
            self._dt(bar.open_ts_ns),
            bar.symbol,
            bar.token,
            bar.timeframe_sec,
            bar.open,
            bar.high,
            bar.low,
            bar.close,
            bar.volume,
            bar.vwap,
            bar.tick_count,
        )
        try:
            self._bar_queue.put_nowait(row)
        except asyncio.QueueFull:
            pass

    def enqueue_order_audit(
        self,
        order: OrderState,
        algo_tag: str,
        source_ip: str,
        risk_snapshot: dict[str, Any] | None = None,
    ) -> None:
        if not self._running:
            return
        req = order.request
        row = (
            self._dt(order.last_update_ns or req.created_ts_ns),
            order.client_order_id,
            req.parent_order_id,
            order.broker_order_id,
            req.strategy_id,
            algo_tag,
            source_ip,
            req.symbol,
            req.token,
            req.exchange.value,
            req.side.value,
            req.product.value,
            req.order_type.value,
            req.quantity,
            req.price,
            req.trigger_price,
            req.mpp_reference_ltp,
            order.status.value,
            order.filled_qty,
            order.avg_fill_price,
            order.rejection_reason or None,
            orjson.dumps(risk_snapshot or {}).decode("utf-8"),
        )
        try:
            self._audit_queue.put_nowait(row)
        except asyncio.QueueFull:
            pass

    def enqueue_latency(self, metric: LatencyMetric) -> None:
        if not self._running:
            return
        row = (
            self._dt(metric.ts_ns),
            metric.stage,
            metric.trace_id,
            metric.duration_us,
            metric.symbol or None,
        )
        try:
            self._latency_queue.put_nowait(row)
        except asyncio.QueueFull:
            pass

    def enqueue_trade(self, trade_row: tuple[Any, ...]) -> None:
        if not self._running:
            return
        try:
            self._trade_queue.put_nowait(trade_row)
        except asyncio.QueueFull:
            pass

    @staticmethod
    def _drain(q: asyncio.Queue[tuple[Any, ...]], max_items: int) -> list[tuple[Any, ...]]:
        items: list[tuple[Any, ...]] = []
        while len(items) < max_items:
            try:
                items.append(q.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    async def _flush_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._flush_interval_sec)
            try:
                await self.flush_all()
            except Exception as exc:
                logger.error("tsdb_flush_error", error=str(exc))

    async def flush_all(self) -> None:
        ticks = self._drain(self._tick_queue, self._batch_size)
        bars = self._drain(self._bar_queue, self._batch_size)
        audits = self._drain(self._audit_queue, self._batch_size)
        latencies = self._drain(self._latency_queue, self._batch_size)
        trades = self._drain(self._trade_queue, self._batch_size)

        if not self._connected or self._pool is None:
            return

        async with self._pool.acquire() as conn:
            if ticks:
                await conn.copy_records_to_table(
                    "market_ticks",
                    records=ticks,
                    columns=[
                        "time", "symbol", "token", "exchange", "ltp",
                        "ltq", "volume", "oi", "bid", "ask", "atp", "recv_ts_ns",
                    ],
                )
            if bars:
                await conn.executemany(
                    """
                    INSERT INTO ohlcv_bars
                        (time, symbol, token, timeframe_sec, open, high, low, close, volume, vwap, tick_count)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (time, symbol, timeframe_sec) DO UPDATE SET
                        high = GREATEST(ohlcv_bars.high, EXCLUDED.high),
                        low = LEAST(ohlcv_bars.low, EXCLUDED.low),
                        close = EXCLUDED.close,
                        volume = EXCLUDED.volume,
                        vwap = EXCLUDED.vwap,
                        tick_count = EXCLUDED.tick_count
                    """,
                    bars,
                )
            if audits:
                await conn.copy_records_to_table(
                    "sebi_order_audit",
                    records=audits,
                    columns=[
                        "event_time", "client_order_id", "parent_order_id",
                        "broker_order_id", "strategy_id", "algo_tag", "source_ip",
                        "symbol", "token", "exchange", "side", "product",
                        "order_type", "requested_qty", "limit_price", "trigger_price",
                        "mpp_reference_ltp", "status", "filled_qty", "avg_fill_price",
                        "rejection_reason", "risk_snapshot",
                    ],
                )
            if latencies:
                await conn.copy_records_to_table(
                    "latency_telemetry",
                    records=latencies,
                    columns=["time", "stage", "trace_id", "duration_us", "symbol"],
                )
            if trades:
                await conn.executemany(
                    """
                    INSERT INTO trade_executions
                        (trade_id, entry_time, exit_time, strategy_id, symbol, exchange,
                         side, quantity, entry_price, exit_price, gross_pnl,
                         total_charges, net_pnl, charge_breakdown, exit_reason)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                    ON CONFLICT (trade_id) DO NOTHING
                    """,
                    trades,
                )
