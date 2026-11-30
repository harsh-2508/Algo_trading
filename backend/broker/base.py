from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from backend.core.models import Exchange, Instrument, OrderRequest, OrderType, Tick

TickCallback = Callable[[Tick], Awaitable[None]]


class BrokerInterface(ABC):
    """Abstract Broker Contract implemented by KotakNeoBroker and PaperBroker."""

    @abstractmethod
    async def verify_egress_ip(self) -> str:
        """Verify outbound IPv4 against AWS_EXPECTED_STATIC_IP before login."""

    @abstractmethod
    async def authenticate(self) -> dict[str, Any]:
        """Run TOTP + MPIN authentication bootstrap."""

    @abstractmethod
    async def connect_feed(self, on_tick: TickCallback) -> None:
        """Connect streaming market data websocket and register tick handler."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Cleanly close streaming feeds and HTTP clients."""

    @abstractmethod
    async def subscribe_ticks(self, instruments: list[Instrument]) -> None:
        """Subscribe to real-time L1/depth ticks for instruments."""

    @abstractmethod
    async def unsubscribe_ticks(self, instruments: list[Instrument]) -> None:
        """Unsubscribe from real-time ticks."""

    @abstractmethod
    async def place_order(self, request: OrderRequest) -> dict[str, Any]:
        """Submit order to broker. Implementations MUST reject naked MKT orders."""

    @abstractmethod
    async def modify_order(
        self,
        broker_order_id: str,
        quantity: int,
        price: float,
        order_type: OrderType = OrderType.LIMIT,
        trigger_price: float = 0.0,
    ) -> dict[str, Any]:
        """Modify an active order."""

    @abstractmethod
    async def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        """Cancel an open/pending order."""

    @abstractmethod
    async def get_order_book(self) -> list[dict[str, Any]]:
        """Fetch current day's order book from broker."""

    @abstractmethod
    async def get_trade_book(self) -> list[dict[str, Any]]:
        """Fetch current day's executed trades from broker."""

    @abstractmethod
    async def get_positions(self) -> list[dict[str, Any]]:
        """Fetch open intraday/net positions from broker."""

    @abstractmethod
    async def get_margins(self) -> dict[str, Any]:
        """Fetch available cash and margin limits."""

    @abstractmethod
    async def get_quote(self, exchange: Exchange, token: str) -> dict[str, Any]:
        """Fetch latest snapshot quote for an instrument."""
