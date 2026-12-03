from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Exchange(StrEnum):
    NSE_CM = "NSE_CM"
    NSE_FO = "NSE_FO"
    BSE_CM = "BSE_CM"
    BSE_FO = "BSE_FO"

    def to_kotak(self) -> str:
        return self.value.lower()

    @classmethod
    def from_kotak(cls, raw: str) -> "Exchange":
        normalized = raw.strip().upper()
        for member in cls:
            if member.value == normalized:
                return member
        raise ValueError(f"Unsupported exchange segment: {raw}")


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    def to_kotak(self) -> str:
        return "B" if self == Side.BUY else "S"

    def opposite(self) -> "Side":
        return Side.SELL if self == Side.BUY else Side.BUY


class ProductType(StrEnum):
    MIS = "MIS"
    NRML = "NRML"
    CNC = "CNC"


class OrderType(StrEnum):
    LIMIT = "L"
    MARKET = "MKT"
    SL = "SL"
    SL_M = "SL-M"


class Validity(StrEnum):
    DAY = "DAY"
    IOC = "IOC"


class OrderStatus(StrEnum):
    CREATED = "CREATED"
    RISK_APPROVED = "RISK_APPROVED"
    RISK_REJECTED = "RISK_REJECTED"
    RATE_LIMITED = "RATE_LIMITED"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"

    def is_terminal(self) -> bool:
        return self in {
            OrderStatus.RISK_REJECTED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        }

    def is_active(self) -> bool:
        return self in {
            OrderStatus.SUBMITTED,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.CANCEL_PENDING,
        }


class SignalAction(StrEnum):
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    EXIT_LONG = "EXIT_LONG"
    EXIT_SHORT = "EXIT_SHORT"
    HOLD = "HOLD"


class RegimeType(StrEnum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    MEAN_REVERTING = "MEAN_REVERTING"
    CHOP_NO_TRADE = "CHOP_NO_TRADE"


class MarketPhase(StrEnum):
    CLOSED = "CLOSED"
    PRE_OPEN = "PRE_OPEN"
    ORB_WINDOW = "ORB_WINDOW"
    CONTINUOUS = "CONTINUOUS"
    ENTRY_CUTOFF = "ENTRY_CUTOFF"
    SQUARE_OFF = "SQUARE_OFF"


@dataclass(frozen=True, slots=True)
class Instrument:
    exchange: Exchange
    token: str
    symbol: str
    trading_symbol: str
    instrument_type: str = "EQ"
    lot_size: int = 1
    tick_size: float = 0.05
    freeze_qty: int = 100000
    expiry: str | None = None
    strike: float = 0.0
    option_type: str | None = None
    underlying: str = ""
    lower_circuit: float = 0.0
    upper_circuit: float = 0.0


@dataclass(frozen=True, slots=True)
class Tick:
    token: str
    symbol: str
    exchange: Exchange
    ltp: float
    ltq: int
    volume: int
    oi: int
    bid: float
    ask: float
    bid_qty: int
    ask_qty: int
    atp: float
    exchange_ts_ns: int
    recv_ts_ns: int


@dataclass(frozen=True, slots=True)
class Bar:
    token: str
    symbol: str
    timeframe_sec: int
    open_ts_ns: int
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float
    tick_count: int
    is_closed: bool = True


@dataclass(frozen=True, slots=True)
class Signal:
    signal_id: str
    strategy_id: str
    symbol: str
    token: str
    exchange: Exchange
    action: SignalAction
    side: Side
    reference_price: float
    stop_loss: float
    target: float
    atr: float
    regime: RegimeType
    confidence: float
    reason: str
    ts_ns: int
    requested_qty: int = 0


@dataclass(frozen=True, slots=True)
class OrderRequest:
    client_order_id: str
    strategy_id: str
    symbol: str
    token: str
    exchange: Exchange
    side: Side
    product: ProductType
    order_type: OrderType
    validity: Validity
    quantity: int
    price: float
    trigger_price: float = 0.0
    disclosed_qty: int = 0
    parent_order_id: str | None = None
    tag: str = ""
    created_ts_ns: int = 0
    slice_index: int = 1
    total_slices: int = 1
    mpp_reference_ltp: float = 0.0
    idempotency_key: str = ""


@dataclass(slots=True)
class OrderState:
    client_order_id: str
    request: OrderRequest
    status: OrderStatus = OrderStatus.CREATED
    broker_order_id: str | None = None
    filled_qty: int = 0
    pending_qty: int = 0
    avg_fill_price: float = 0.0
    rejection_reason: str = ""
    submitted_ts_ns: int = 0
    ack_ts_ns: int = 0
    filled_ts_ns: int = 0
    last_update_ns: int = 0

    def __post_init__(self) -> None:
        if self.pending_qty == 0 and self.status == OrderStatus.CREATED:
            self.pending_qty = self.request.quantity


@dataclass(slots=True)
class Position:
    symbol: str
    token: str
    exchange: Exchange
    product: ProductType
    side: Side
    quantity: int
    avg_entry_price: float
    ltp: float
    strategy_id: str
    stop_loss: float = 0.0
    target: float = 0.0
    initial_risk_r: float = 0.0
    atr: float = 0.0
    breakeven_armed: bool = False
    trailing_active: bool = False
    realized_pnl: float = 0.0
    sl_order_id: str | None = None
    opened_ts_ns: int = 0
    updated_ts_ns: int = 0

    @property
    def unrealized_pnl(self) -> float:
        if self.quantity <= 0:
            return 0.0
        direction = 1.0 if self.side == Side.BUY else -1.0
        return (self.ltp - self.avg_entry_price) * self.quantity * direction

    @property
    def notional_value(self) -> float:
        return abs(self.quantity * self.ltp)


@dataclass(frozen=True, slots=True)
class LatencyMetric:
    stage: str
    trace_id: str
    duration_us: float
    ts_ns: int
    symbol: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RiskDecision:
    approved: bool
    reason: str
    approved_qty: int
    limit_price: float
    mpp_ref_ltp: float
    risk_snapshot: dict[str, Any] = field(default_factory=dict)
