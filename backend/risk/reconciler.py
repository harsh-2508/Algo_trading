from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from backend.broker.base import BrokerInterface
from backend.core.clock import MarketClock
from backend.core.logger import get_logger
from backend.core.models import OrderStatus, Position
from backend.execution.order_manager import OrderManager
from backend.risk.firewall import RiskFirewall

logger = get_logger(__name__)


class PositionOrderReconciler:
    """5-second reconciliation loop detecting ghost positions and missed order updates."""

    def __init__(
        self,
        broker: BrokerInterface,
        order_manager: OrderManager,
        risk_firewall: RiskFirewall,
        clock: MarketClock,
        open_positions: dict[str, Position],
        interval_sec: float = 5.0,
        alert_cb: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._broker = broker
        self._order_mgr = order_manager
        self._risk = risk_firewall
        self._clock = clock
        self._positions = open_positions
        self._interval_sec = interval_sec
        self._alert_cb = alert_cb
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self.last_reconcile_ok = True
        self.last_discrepancies: list[str] = []

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="broker-reconciler")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while self._running:
            await asyncio.sleep(self._interval_sec)
            if not self._clock.is_market_open():
                continue
            try:
                await self.reconcile_once()
            except Exception as exc:
                logger.error("reconciler_cycle_error", error=str(exc))

    async def reconcile_once(self) -> list[str]:
        discrepancies: list[str] = []

        broker_orders = await self._broker.get_order_book()
        broker_positions = await self._broker.get_positions()

        # 1. Sync order states from broker orderbook
        by_boid: dict[str, dict[str, Any]] = {}
        for bo in broker_orders:
            oid = str(bo.get("nOrdNo") or bo.get("broker_order_id") or "")
            if oid:
                by_boid[oid] = bo

        for order in self._order_mgr.active_orders():
            if not order.broker_order_id or order.broker_order_id not in by_boid:
                continue
            bo = by_boid[order.broker_order_id]
            raw_status = str(bo.get("ordSt") or bo.get("status") or "").lower()
            filled_qty = int(bo.get("fldQty") or bo.get("filled_qty") or 0)
            avg_px = float(bo.get("avgPrc") or bo.get("avg_fill_price") or 0.0)

            if raw_status in {"complete", "filled", "traded"}:
                await self._order_mgr.apply_broker_update(
                    order.client_order_id,
                    OrderStatus.FILLED,
                    filled_qty=filled_qty or order.request.quantity,
                    avg_fill_price=avg_px or order.request.price,
                )
            elif raw_status in {"cancelled", "canceled"}:
                await self._order_mgr.apply_broker_update(
                    order.client_order_id, OrderStatus.CANCELLED
                )
            elif raw_status in {"rejected"}:
                await self._order_mgr.apply_broker_update(
                    order.client_order_id,
                    OrderStatus.REJECTED,
                    reason=str(bo.get("rejRsn") or "broker_rejected"),
                )
            elif raw_status in {"open", "pending"} and order.status == OrderStatus.SUBMITTED:
                await self._order_mgr.apply_broker_update(
                    order.client_order_id, OrderStatus.OPEN
                )

        # 2. Detect ghost positions or quantity mismatches
        broker_net_qty: dict[str, int] = {}
        for bp in broker_positions:
            sym = str(bp.get("trdSym") or bp.get("symbol") or "")
            if not sym:
                continue
            buy_qty = int(bp.get("flBuyQty") or bp.get("buy_qty") or 0)
            sell_qty = int(bp.get("flSellQty") or bp.get("sell_qty") or 0)
            net_qty = int(bp.get("netQty") if "netQty" in bp else (buy_qty - sell_qty))
            if net_qty != 0:
                broker_net_qty[sym] = net_qty

        for sym, b_qty in broker_net_qty.items():
            local_pos = self._positions.get(sym)
            local_signed = 0
            if local_pos and local_pos.quantity > 0:
                local_signed = (
                    local_pos.quantity
                    if local_pos.side.value == "BUY"
                    else -local_pos.quantity
                )
            if local_signed != b_qty:
                msg = f"POSITION_MISMATCH({sym}): local={local_signed}, broker={b_qty}"
                discrepancies.append(msg)

        for sym, local_pos in self._positions.items():
            if local_pos.quantity > 0 and sym not in broker_net_qty:
                msg = f"LOCAL_POSITION_MISSING_AT_BROKER({sym}): local={local_pos.quantity}"
                discrepancies.append(msg)

        self.last_discrepancies = discrepancies
        self.last_reconcile_ok = len(discrepancies) == 0

        if discrepancies:
            logger.critical("reconciliation_discrepancy_detected", items=discrepancies)
            if self._alert_cb is not None:
                await self._alert_cb("⚠️ RECONCILIATION MISMATCH:\n" + "\n".join(discrepancies))

        return discrepancies
