from __future__ import annotations

import asyncio
from typing import Any
import uuid

from backend.broker.base import BrokerInterface, TickCallback
from backend.core.clock import MarketClock
from backend.core.logger import get_logger
from backend.core.models import (
    Exchange,
    Instrument,
    OrderRequest,
    OrderType,
    Side,
    Tick,
)

logger = get_logger(__name__)


class PaperBroker(BrokerInterface):
    """Realistic Paper-Trading Broker implementing BrokerInterface against live/replay ticks."""

    def __init__(
        self,
        clock: MarketClock,
        initial_cash: float = 500_000.0,
        slippage_bps: float = 1.5,
        expected_ip: str = "127.0.0.1",
    ) -> None:
        self._clock = clock
        self._initial_cash = initial_cash
        self._available_cash = initial_cash
        self._slippage_bps = slippage_bps
        self._expected_ip = expected_ip

        self._on_tick: TickCallback | None = None
        self._subscribed: dict[str, Instrument] = {}
        self._latest_ticks: dict[str, Tick] = {}
        self._orders: dict[str, dict[str, Any]] = {}
        self._trades: list[dict[str, Any]] = []
        # symbol -> {net_qty, avg_price, buy_qty, sell_qty, exchange}
        self._positions: dict[str, dict[str, Any]] = {}
        self._order_seq = 0

    async def verify_egress_ip(self) -> str:
        return self._expected_ip

    async def authenticate(self) -> dict[str, Any]:
        logger.info("paper_broker_authenticated", cash=self._initial_cash)
        return {"stat": "Ok", "mode": "paper", "verified_ip": self._expected_ip}

    async def connect_feed(self, on_tick: TickCallback) -> None:
        self._on_tick = on_tick

    async def disconnect(self) -> None:
        self._on_tick = None

    async def subscribe_ticks(self, instruments: list[Instrument]) -> None:
        for inst in instruments:
            self._subscribed[f"{inst.exchange.value}:{inst.token}"] = inst

    async def unsubscribe_ticks(self, instruments: list[Instrument]) -> None:
        for inst in instruments:
            self._subscribed.pop(f"{inst.exchange.value}:{inst.token}", None)

    async def ingest_tick(self, tick: Tick) -> None:
        """Feed live or historical replay tick into PaperBroker & downstream engine."""
        self._latest_ticks[tick.symbol] = tick
        await self._match_open_orders(tick)
        if self._on_tick is not None:
            await self._on_tick(tick)

    async def _match_open_orders(self, tick: Tick) -> None:
        for oid, ord_rec in list(self._orders.items()):
            if ord_rec["ordSt"] != "open" or ord_rec["trdSym"] != tick.symbol:
                continue
            side = ord_rec["trnsTp"]
            limit_px = float(ord_rec["prc"])
            can_fill = (side == "B" and tick.ltp <= limit_px) or (
                side == "S" and tick.ltp >= limit_px
            )
            if can_fill:
                fill_px = self._apply_slippage(tick.ltp, Side.BUY if side == "B" else Side.SELL)
                self._fill_order(ord_rec, fill_px)

    def _apply_slippage(self, ref_px: float, side: Side) -> float:
        slip = ref_px * (self._slippage_bps / 10_000.0)
        raw = (ref_px + slip) if side == Side.BUY else max(0.05, ref_px - slip)
        return round(round(raw / 0.05) * 0.05, 2)

    def _fill_order(self, ord_rec: dict[str, Any], fill_px: float) -> None:
        qty = int(ord_rec["qty"])
        sym = ord_rec["trdSym"]
        side_str = ord_rec["trnsTp"]
        side = Side.BUY if side_str == "B" else Side.SELL

        ord_rec["ordSt"] = "complete"
        ord_rec["fldQty"] = qty
        ord_rec["avgPrc"] = fill_px

        pos = self._positions.setdefault(
            sym,
            {
                "trdSym": sym,
                "exSeg": ord_rec["exSeg"],
                "netQty": 0,
                "flBuyQty": 0,
                "flSellQty": 0,
                "avgPrc": 0.0,
            },
        )
        if side == Side.BUY:
            pos["flBuyQty"] += qty
            new_net = pos["netQty"] + qty
            if pos["netQty"] >= 0:
                total_cost = pos["avgPrc"] * pos["netQty"] + fill_px * qty
                pos["avgPrc"] = (total_cost / new_net) if new_net > 0 else 0.0
            pos["netQty"] = new_net
        else:
            pos["flSellQty"] += qty
            new_net = pos["netQty"] - qty
            if pos["netQty"] <= 0:
                total_cost = pos["avgPrc"] * abs(pos["netQty"]) + fill_px * qty
                pos["avgPrc"] = (total_cost / abs(new_net)) if new_net < 0 else 0.0
            pos["netQty"] = new_net

        self._trades.append(
            {
                "trade_id": f"ptr_{uuid.uuid4().hex[:8]}",
                "nOrdNo": ord_rec["nOrdNo"],
                "trdSym": sym,
                "side": side.value,
                "qty": qty,
                "fill_price": fill_px,
                "ts_ns": self._clock.now_ns(),
            }
        )

    async def place_order(self, request: OrderRequest) -> dict[str, Any]:
        if request.order_type == OrderType.MARKET:
            raise ValueError("PaperBroker enforces SEBI MPP: naked MKT orders prohibited")

        self._order_seq += 1
        broker_id = f"PAPER_{self._order_seq:06d}"
        tick = self._latest_ticks.get(request.symbol)
        ref_ltp = tick.ltp if tick else (request.mpp_reference_ltp or request.price)

        ord_rec: dict[str, Any] = {
            "nOrdNo": broker_id,
            "client_order_id": request.client_order_id,
            "trdSym": request.symbol,
            "exSeg": request.exchange.to_kotak(),
            "trnsTp": request.side.to_kotak(),
            "ordTp": request.order_type.value,
            "prod": request.product.value,
            "qty": request.quantity,
            "prc": request.price,
            "trgPrc": request.trigger_price,
            "ordSt": "open",
            "fldQty": 0,
            "avgPrc": 0.0,
        }
        self._orders[broker_id] = ord_rec

        # Marketable limit fill check
        is_marketable = (
            (request.side == Side.BUY and request.price >= ref_ltp)
            or (request.side == Side.SELL and request.price <= ref_ltp)
        )
        if request.order_type == OrderType.LIMIT and is_marketable:
            fill_px = self._apply_slippage(ref_ltp, request.side)
            self._fill_order(ord_rec, fill_px)
            return {
                "stat": "Ok",
                "nOrdNo": broker_id,
                "instant_fill": True,
                "avg_fill_price": fill_px,
            }

        return {"stat": "Ok", "nOrdNo": broker_id, "instant_fill": False}

    async def modify_order(
        self,
        broker_order_id: str,
        quantity: int,
        price: float,
        order_type: OrderType = OrderType.LIMIT,
        trigger_price: float = 0.0,
    ) -> dict[str, Any]:
        if order_type == OrderType.MARKET:
            raise ValueError("Naked MKT order modification prohibited")
        ord_rec = self._orders.get(broker_order_id)
        if not ord_rec or ord_rec["ordSt"] != "open":
            return {"stat": "Not_Ok", "errMsg": "Order not modifiable"}
        ord_rec["qty"] = quantity
        ord_rec["prc"] = price
        ord_rec["trgPrc"] = trigger_price
        return {"stat": "Ok", "nOrdNo": broker_order_id}

    async def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        ord_rec = self._orders.get(broker_order_id)
        if not ord_rec or ord_rec["ordSt"] != "open":
            return {"stat": "Not_Ok", "errMsg": "Order not cancellable"}
        ord_rec["ordSt"] = "cancelled"
        return {"stat": "Ok", "nOrdNo": broker_order_id}

    async def get_order_book(self) -> list[dict[str, Any]]:
        return list(self._orders.values())

    async def get_trade_book(self) -> list[dict[str, Any]]:
        return list(self._trades)

    async def get_positions(self) -> list[dict[str, Any]]:
        return [p for p in self._positions.values() if p["netQty"] != 0]

    async def get_margins(self) -> dict[str, Any]:
        return {"Net": self._available_cash, "Collateral": 0.0}

    async def get_quote(self, exchange: Exchange, token: str) -> dict[str, Any]:
        for t in self._latest_ticks.values():
            if t.token == token:
                return {"ltp": t.ltp, "bid": t.bid, "ask": t.ask, "volume": t.volume}
        return {}
