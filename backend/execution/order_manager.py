from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
import math
from typing import Any
import uuid

from backend.broker.base import BrokerInterface
from backend.core.clock import MarketClock
from backend.core.config import ExecutionConfig
from backend.core.logger import MicrosecondProfiler, get_logger
from backend.core.models import (
    Instrument,
    OrderRequest,
    OrderState,
    OrderStatus,
    OrderType,
    Position,
    ProductType,
    RiskDecision,
    Side,
    Signal,
    SignalAction,
    Tick,
    Validity,
)
from backend.risk.firewall import RiskFirewall
from backend.risk.rate_limiter import MPPCalculator, TokenBucketRateLimiter
from backend.storage.redis_store import RedisStore
from backend.storage.tsdb_writer import TSDBWriter

logger = get_logger(__name__)

VALID_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    OrderStatus.CREATED: {
        OrderStatus.RISK_APPROVED,
        OrderStatus.RISK_REJECTED,
        OrderStatus.CANCELLED,
    },
    OrderStatus.RISK_APPROVED: {
        OrderStatus.RATE_LIMITED,
        OrderStatus.SUBMITTED,
        OrderStatus.REJECTED,
        OrderStatus.CANCELLED,
    },
    OrderStatus.RATE_LIMITED: {
        OrderStatus.SUBMITTED,
        OrderStatus.REJECTED,
        OrderStatus.CANCELLED,
    },
    OrderStatus.SUBMITTED: {
        OrderStatus.OPEN,
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCEL_PENDING,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    },
    OrderStatus.OPEN: {
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCEL_PENDING,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    },
    OrderStatus.PARTIALLY_FILLED: {
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.FILLED,
        OrderStatus.CANCEL_PENDING,
        OrderStatus.CANCELLED,
        OrderStatus.EXPIRED,
    },
    OrderStatus.CANCEL_PENDING: {
        OrderStatus.CANCELLED,
        OrderStatus.FILLED,
        OrderStatus.PARTIALLY_FILLED,
        OrderStatus.REJECTED,
    },
    OrderStatus.RISK_REJECTED: set(),
    OrderStatus.FILLED: set(),
    OrderStatus.CANCELLED: set(),
    OrderStatus.REJECTED: set(),
    OrderStatus.EXPIRED: set(),
}


class IllegalStateTransitionError(RuntimeError):
    """Raised on invalid Order FSM transition."""


FillCallback = Callable[[OrderState], Awaitable[None]]


class OrderManager:
    """Async Order State Machine with SEBI 8 OPS Throttling & Freeze-Qty Iceberg Slicing."""

    def __init__(
        self,
        broker: BrokerInterface,
        risk_firewall: RiskFirewall,
        rate_limiter: TokenBucketRateLimiter,
        redis_store: RedisStore,
        tsdb_writer: TSDBWriter,
        clock: MarketClock,
        exec_config: ExecutionConfig | None = None,
        profiler: MicrosecondProfiler | None = None,
        algo_tag: str = "KOTAK_ULL_ORB_V1",
        source_ip: str = "127.0.0.1",
    ) -> None:
        self._broker = broker
        self._risk = risk_firewall
        self._limiter = rate_limiter
        self._redis = redis_store
        self._tsdb = tsdb_writer
        self._clock = clock
        self._exec_cfg = exec_config or ExecutionConfig()
        self._profiler = profiler or MicrosecondProfiler()
        self._algo_tag = algo_tag
        self._source_ip = source_ip

        self._orders: dict[str, OrderState] = {}
        self._by_broker_id: dict[str, str] = {}
        self._idempotent_orders: dict[str, list[OrderState]] = {}
        self._on_fill: FillCallback | None = None
        self._lock = asyncio.Lock()

    def set_source_ip(self, ip: str) -> None:
        self._source_ip = ip

    def set_fill_callback(self, cb: FillCallback) -> None:
        self._on_fill = cb

    def get_order(self, client_order_id: str) -> OrderState | None:
        return self._orders.get(client_order_id)

    def all_orders(self) -> list[OrderState]:
        return list(self._orders.values())

    def active_orders(self) -> list[OrderState]:
        return [o for o in self._orders.values() if o.status.is_active()]

    def slice_for_freeze_qty(
        self,
        total_qty: int,
        freeze_qty: int,
        lot_size: int,
    ) -> list[int]:
        if total_qty <= 0:
            return []
        lot = max(1, lot_size)
        max_slice = max(lot, (freeze_qty // lot) * lot)
        if total_qty <= max_slice:
            return [total_qty]

        num_slices = math.ceil(total_qty / max_slice)
        slices: list[int] = []
        remaining = total_qty
        for _ in range(num_slices):
            qty = min(remaining, max_slice)
            qty = (qty // lot) * lot
            if qty > 0:
                slices.append(qty)
                remaining -= qty
        if remaining > 0:
            slices.append(remaining)
        return slices

    async def transition(
        self,
        order: OrderState,
        new_status: OrderStatus,
        *,
        broker_order_id: str | None = None,
        filled_qty: int | None = None,
        avg_fill_price: float | None = None,
        reason: str = "",
        risk_snapshot: dict[str, object] | None = None,
    ) -> OrderState:
        if new_status != order.status and new_status not in VALID_TRANSITIONS[order.status]:
            raise IllegalStateTransitionError(
                f"Illegal FSM transition for {order.client_order_id}: "
                f"{order.status.value} -> {new_status.value}"
            )

        now_ns = self._clock.now_ns()
        order.status = new_status
        order.last_update_ns = now_ns

        if broker_order_id:
            order.broker_order_id = broker_order_id
            self._by_broker_id[broker_order_id] = order.client_order_id

        if filled_qty is not None:
            order.filled_qty = max(order.filled_qty, filled_qty)
            order.pending_qty = max(0, order.request.quantity - order.filled_qty)
        if avg_fill_price is not None and avg_fill_price > 0:
            order.avg_fill_price = avg_fill_price
        if reason:
            order.rejection_reason = reason

        if new_status == OrderStatus.SUBMITTED:
            order.submitted_ts_ns = now_ns
        elif new_status == OrderStatus.OPEN:
            order.ack_ts_ns = now_ns
        elif new_status == OrderStatus.FILLED:
            order.filled_ts_ns = now_ns
            order.filled_qty = order.request.quantity
            order.pending_qty = 0

        await self._redis.set_order(order)
        self._tsdb.enqueue_order_audit(
            order=order,
            algo_tag=self._algo_tag,
            source_ip=self._source_ip,
            risk_snapshot=risk_snapshot,
        )
        return order

    async def apply_broker_update(
        self,
        client_order_id_or_broker_id: str,
        new_status: OrderStatus,
        *,
        filled_qty: int | None = None,
        avg_fill_price: float | None = None,
        reason: str = "",
    ) -> OrderState | None:
        async with self._lock:
            cid = self._by_broker_id.get(
                client_order_id_or_broker_id, client_order_id_or_broker_id
            )
            order = self._orders.get(cid)
            if order is None or order.status.is_terminal():
                return order

            prev_status = order.status
            await self.transition(
                order,
                new_status,
                filled_qty=filled_qty,
                avg_fill_price=avg_fill_price,
                reason=reason,
            )

        if (
            order.status == OrderStatus.FILLED
            and prev_status != OrderStatus.FILLED
            and self._on_fill is not None
        ):
            await self._on_fill(order)
        return order

    async def execute_signal(
        self,
        signal: Signal,
        instrument: Instrument,
        latest_tick: Tick | None,
        open_positions: dict[str, Any],
        product: ProductType = ProductType.MIS,
        available_margin: float | None = None,
        idempotency_key: str | None = None,
    ) -> list[OrderState]:
        """Full hot-path: Idempotency -> RiskFirewall -> Slicer -> 8 OPS Limiter -> Broker."""
        idem_key = (
            idempotency_key
            or f"{signal.strategy_id}:{instrument.trading_symbol}:{signal.action.value}:{signal.ts_ns or signal.signal_id}"
        )
        if idem_key in self._idempotent_orders:
            logger.info("idempotent_order_deduplicated_local", idempotency_key=idem_key)
            return list(self._idempotent_orders[idem_key])

        prior_id = await self._redis.claim_idempotency_key(idem_key, signal.signal_id)
        if prior_id is not None and idem_key in self._idempotent_orders:
            logger.info("idempotent_order_deduplicated_redis", idempotency_key=idem_key, prior_id=prior_id)
            return list(self._idempotent_orders[idem_key])

        t0 = self._profiler.start()
        decision: RiskDecision = await self._risk.evaluate(
            signal=signal,
            instrument=instrument,
            latest_tick=latest_tick,
            open_positions=open_positions,
            available_margin=available_margin,
        )
        self._profiler.stop("risk_check_us", t0)

        if not decision.approved:
            rejected_req = OrderRequest(
                client_order_id=f"coid_{uuid.uuid4().hex[:12]}",
                strategy_id=signal.strategy_id,
                symbol=instrument.trading_symbol,
                token=instrument.token,
                exchange=instrument.exchange,
                side=signal.side,
                product=product,
                order_type=OrderType.LIMIT,
                validity=Validity.DAY,
                quantity=signal.requested_qty,
                price=decision.limit_price,
                tag=signal.signal_id[:20],
                created_ts_ns=self._clock.now_ns(),
                mpp_reference_ltp=decision.mpp_ref_ltp,
                idempotency_key=idem_key,
            )
            state = OrderState(
                client_order_id=rejected_req.client_order_id,
                request=rejected_req,
            )
            self._orders[state.client_order_id] = state
            await self.transition(
                state,
                OrderStatus.RISK_REJECTED,
                reason=decision.reason,
                risk_snapshot=decision.risk_snapshot,
            )
            logger.warning(
                "order_risk_rejected",
                symbol=instrument.trading_symbol,
                reason=decision.reason,
            )
            self._idempotent_orders[idem_key] = [state]
            return [state]

        slices = self.slice_for_freeze_qty(
            total_qty=decision.approved_qty,
            freeze_qty=instrument.freeze_qty,
            lot_size=instrument.lot_size,
        )
        parent_id = f"par_{uuid.uuid4().hex[:10]}" if len(slices) > 1 else None
        results: list[OrderState] = []

        for idx, slice_qty in enumerate(slices, start=1):
            t_ord = self._profiler.start()
            coid = f"coid_{uuid.uuid4().hex[:12]}"
            is_exit = signal.action in {SignalAction.EXIT_LONG, SignalAction.EXIT_SHORT}
            order_tag = (
                signal.reason[:24]
                if (is_exit and signal.reason)
                else signal.strategy_id[:16]
            )
            req = OrderRequest(
                client_order_id=coid,
                parent_order_id=parent_id,
                strategy_id=signal.strategy_id,
                symbol=instrument.trading_symbol,
                token=instrument.token,
                exchange=instrument.exchange,
                side=signal.side,
                product=product,
                order_type=OrderType.LIMIT,  # SEBI MPP: Always marketable LIMIT, never MKT
                validity=Validity.DAY,
                quantity=slice_qty,
                price=decision.limit_price,
                tag=order_tag,
                created_ts_ns=self._clock.now_ns(),
                slice_index=idx,
                total_slices=len(slices),
                mpp_reference_ltp=decision.mpp_ref_ltp,
                idempotency_key=f"{idem_key}:slice{idx}",
            )
            order = OrderState(client_order_id=coid, request=req)
            self._orders[coid] = order
            await self.transition(
                order, OrderStatus.RISK_APPROVED, risk_snapshot=decision.risk_snapshot
            )

            acquired = await self._limiter.acquire(tokens=1.0, timeout_sec=5.0)
            if not acquired:
                await self.transition(order, OrderStatus.RATE_LIMITED)
                await self.transition(
                    order,
                    OrderStatus.REJECTED,
                    reason="SEBI_8OPS_RATE_LIMIT_TIMEOUT",
                )
                results.append(order)
                continue

            await self.transition(order, OrderStatus.SUBMITTED)
            try:
                resp = await self._broker.place_order(req)
                self._profiler.stop("order_dispatch_us", t_ord)

                broker_id = str(
                    resp.get("nOrdNo")
                    or resp.get("order_id")
                    or resp.get("broker_order_id")
                    or f"brk_{uuid.uuid4().hex[:8]}"
                )
                status_str = str(resp.get("stat") or resp.get("status") or "Ok").lower()

                if status_str in {"not_ok", "error", "rejected"}:
                    await self.transition(
                        order,
                        OrderStatus.REJECTED,
                        broker_order_id=broker_id,
                        reason=str(resp.get("errMsg") or resp.get("message") or "broker_error"),
                    )
                elif resp.get("instant_fill"):
                    fill_px = float(resp.get("avg_fill_price") or req.price)
                    await self.transition(
                        order,
                        OrderStatus.FILLED,
                        broker_order_id=broker_id,
                        filled_qty=req.quantity,
                        avg_fill_price=fill_px,
                    )
                    if self._on_fill is not None:
                        await self._on_fill(order)
                else:
                    await self.transition(
                        order, OrderStatus.OPEN, broker_order_id=broker_id
                    )
            except Exception as exc:
                await self.transition(
                    order, OrderStatus.REJECTED, reason=f"dispatch_exception:{exc}"
                )
                logger.error("order_dispatch_failed", coid=coid, error=str(exc))

            results.append(order)
            if idx < len(slices):
                await asyncio.sleep(self._exec_cfg.iceberg_slice_delay_ms / 1000.0)

        self._idempotent_orders[idem_key] = results
        return results

    def _compute_sl_limit_price(
        self,
        trigger_px: float,
        exit_side: Side,
        tick_size: float,
        mpp_calc: MPPCalculator,
    ) -> float:
        slip = self._exec_cfg.sl_limit_slippage_pct / 100.0
        if exit_side == Side.SELL:
            raw = max(tick_size, trigger_px * (1.0 - slip))
            return mpp_calc.round_to_tick(raw, tick_size=tick_size, mode="floor")
        raw = max(tick_size, trigger_px * (1.0 + slip))
        return mpp_calc.round_to_tick(raw, tick_size=tick_size, mode="ceil")

    async def place_protective_sl_order(
        self,
        position: Position,
        instrument: Instrument,
        mpp_calc: MPPCalculator,
    ) -> OrderState | None:
        """Place a resting broker-side SL order so crashes never leave positions naked."""
        if position.quantity <= 0 or position.stop_loss <= 0:
            return None
        if position.sl_order_id:
            existing = self._orders.get(position.sl_order_id)
            if existing is not None and existing.status.is_active():
                return existing

        tick_size = instrument.tick_size or self._exec_cfg.default_tick_size
        exit_side = position.side.opposite()
        trigger_px = mpp_calc.round_to_tick(position.stop_loss, tick_size=tick_size)
        limit_px = self._compute_sl_limit_price(trigger_px, exit_side, tick_size, mpp_calc)

        coid = f"sl_{uuid.uuid4().hex[:12]}"
        req = OrderRequest(
            client_order_id=coid,
            strategy_id=position.strategy_id,
            symbol=instrument.trading_symbol,
            token=instrument.token,
            exchange=instrument.exchange,
            side=exit_side,
            product=position.product,
            order_type=OrderType.SL,
            validity=Validity.DAY,
            quantity=position.quantity,
            price=limit_px,
            trigger_price=trigger_px,
            tag="PROTECTIVE_SL",
            created_ts_ns=self._clock.now_ns(),
            mpp_reference_ltp=trigger_px,
            idempotency_key=f"sl:{position.symbol}:{position.opened_ts_ns}",
        )
        order = OrderState(client_order_id=coid, request=req)
        self._orders[coid] = order
        await self.transition(order, OrderStatus.RISK_APPROVED, reason="PROTECTIVE_SL_AUTO")

        acquired = await self._limiter.acquire(tokens=1.0, timeout_sec=3.0)
        if not acquired:
            await self.transition(order, OrderStatus.RATE_LIMITED)
            await self.transition(order, OrderStatus.REJECTED, reason="SL_RATE_LIMIT_TIMEOUT")
            return order

        await self.transition(order, OrderStatus.SUBMITTED)
        try:
            resp = await self._broker.place_order(req)
            broker_id = str(
                resp.get("nOrdNo")
                or resp.get("order_id")
                or resp.get("broker_order_id")
                or f"brk_{uuid.uuid4().hex[:8]}"
            )
            status_str = str(resp.get("stat") or resp.get("status") or "Ok").lower()
            if status_str in {"not_ok", "error", "rejected"}:
                await self.transition(
                    order,
                    OrderStatus.REJECTED,
                    broker_order_id=broker_id,
                    reason=str(resp.get("errMsg") or resp.get("message") or "sl_broker_error"),
                )
            elif resp.get("instant_fill"):
                fill_px = float(resp.get("avg_fill_price") or limit_px)
                await self.transition(
                    order,
                    OrderStatus.FILLED,
                    broker_order_id=broker_id,
                    filled_qty=req.quantity,
                    avg_fill_price=fill_px,
                )
                if self._on_fill is not None:
                    await self._on_fill(order)
            else:
                await self.transition(order, OrderStatus.OPEN, broker_order_id=broker_id)
                position.sl_order_id = coid
        except Exception as exc:
            await self.transition(order, OrderStatus.REJECTED, reason=f"sl_dispatch_err:{exc}")
            logger.error("protective_sl_place_failed", symbol=position.symbol, error=str(exc))
        return order

    async def modify_protective_sl_order(
        self,
        position: Position,
        instrument: Instrument,
        mpp_calc: MPPCalculator,
    ) -> bool:
        """Update resting broker-side SL order when breakeven or ATR trailing advances."""
        if not position.sl_order_id or position.stop_loss <= 0:
            return False
        order = self._orders.get(position.sl_order_id)
        if order is None or not order.status.is_active() or not order.broker_order_id:
            return False

        tick_size = instrument.tick_size or self._exec_cfg.default_tick_size
        exit_side = position.side.opposite()
        new_trigger = mpp_calc.round_to_tick(position.stop_loss, tick_size=tick_size)
        new_limit = self._compute_sl_limit_price(new_trigger, exit_side, tick_size, mpp_calc)

        if abs(order.request.trigger_price - new_trigger) < (tick_size / 2.0):
            return True

        try:
            acquired = await self._limiter.acquire(tokens=1.0, timeout_sec=2.0)
            if not acquired:
                return False
            resp = await self._broker.modify_order(
                broker_order_id=order.broker_order_id,
                quantity=position.quantity,
                price=new_limit,
                order_type=OrderType.SL,
                trigger_price=new_trigger,
            )
            status_str = str(resp.get("stat") or resp.get("status") or "Ok").lower()
            if status_str in {"not_ok", "error"}:
                return False
            order.request = replace(
                order.request,
                quantity=position.quantity,
                price=new_limit,
                trigger_price=new_trigger,
            )
            order.last_update_ns = self._clock.now_ns()
            await self._redis.set_order(order)
            return True
        except Exception as exc:
            logger.warning("protective_sl_modify_failed", symbol=position.symbol, error=str(exc))
            return False

    async def cancel_order(self, client_or_broker_id: str) -> bool:
        """Cancel a specific active order; returns False if already filled or failed."""
        cid = self._by_broker_id.get(client_or_broker_id, client_or_broker_id)
        order = self._orders.get(cid)
        if order is None:
            return False
        if order.status == OrderStatus.FILLED:
            return False
        if order.status.is_terminal():
            return True
        if not order.broker_order_id:
            await self.transition(order, OrderStatus.CANCELLED)
            return True
        try:
            await self._limiter.acquire(tokens=1.0, timeout_sec=2.0)
            await self.transition(order, OrderStatus.CANCEL_PENDING)
            resp = await self._broker.cancel_order(order.broker_order_id)
            status_str = str(resp.get("stat") or resp.get("status") or "Ok").lower()
            if status_str in {"not_ok", "error"}:
                return False
            await self.transition(order, OrderStatus.CANCELLED)
            return True
        except Exception as exc:
            logger.error("cancel_order_failed", coid=order.client_order_id, error=str(exc))
            return False

    async def cancel_all_open_orders(self) -> int:
        cancelled = 0
        for order in self.active_orders():
            if await self.cancel_order(order.client_order_id):
                cancelled += 1
        return cancelled
