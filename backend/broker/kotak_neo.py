from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import struct
import time
from typing import Any

import httpx

from backend.broker.base import BrokerInterface, TickCallback
from backend.broker.scrip_master import ScripMasterManager
from backend.core.clock import MarketClock
from backend.core.config import AppSettings
from backend.core.logger import get_logger
from backend.core.models import Exchange, Instrument, OrderRequest, OrderType, Tick

try:
    import pyotp
except ImportError:  # pragma: no cover
    pyotp = None  # type: ignore[assignment]

try:
    from neo_api_client import NeoAPI
except ImportError:  # pragma: no cover
    NeoAPI = None  # type: ignore[assignment]

logger = get_logger(__name__)


def generate_totp(secret: str) -> str:
    """Generate RFC 6238 6-digit TOTP via pyotp (with pure-stdlib fallback)."""
    cleaned = secret.strip().replace(" ", "").upper()
    if pyotp is not None:
        return pyotp.TOTP(cleaned).now()
    # Standard RFC 6238 HMAC-SHA1 TOTP fallback
    key = base64.b32decode(cleaned + "=" * ((8 - len(cleaned) % 8) % 8))
    counter = int(time.time() // 30)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code:06d}"


class StaticIPMismatchError(RuntimeError):
    """Raised when EC2 outbound IPv4 does not match AWS_EXPECTED_STATIC_IP."""


class KotakNeoBroker(BrokerInterface):
    """Production Kotak Neo Trade API v3 Adapter with SEBI 2026 guardrails."""

    def __init__(
        self,
        settings: AppSettings,
        clock: MarketClock,
        scrip_master: ScripMasterManager,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._scrip_master = scrip_master
        self._client: Any | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_tick: TickCallback | None = None
        self._subscribed: dict[str, Instrument] = {}
        self._last_tick_ns: dict[str, int] = {}
        self._watchdog_task: asyncio.Task[None] | None = None
        self._running = False
        self._verified_ip: str = ""
        self._authenticated = False
        self._stale_alert_cb: Any | None = None

    @property
    def verified_ip(self) -> str:
        return self._verified_ip

    def set_stale_alert_callback(self, cb: Any) -> None:
        self._stale_alert_cb = cb

    async def verify_egress_ip(self) -> str:
        expected = self._settings.aws_expected_static_ip.strip()
        urls = self._settings.broker.ip_check_urls
        timeout = self._settings.broker.ip_check_timeout_sec
        observed_ip = ""

        async with httpx.AsyncClient(http2=True, timeout=timeout) as client:
            for url in urls:
                try:
                    resp = await client.get(url)
                    if resp.status_code == 200 and resp.text.strip():
                        observed_ip = resp.text.strip()
                        break
                except Exception as exc:
                    logger.warning("ip_check_endpoint_failed", url=url, error=str(exc))

        if not observed_ip:
            if self._settings.enforce_static_ip_check:
                raise StaticIPMismatchError("Unable to resolve outbound public IPv4")
            return "unknown"

        self._verified_ip = observed_ip
        if self._settings.enforce_static_ip_check and expected and observed_ip != expected:
            logger.critical(
                "static_ip_mismatch_abort",
                expected=expected,
                observed=observed_ip,
            )
            raise StaticIPMismatchError(
                f"Outbound IPv4 {observed_ip} != AWS_EXPECTED_STATIC_IP {expected}"
            )

        logger.info("static_ip_verified", ip=observed_ip, expected=expected)
        return observed_ip

    async def authenticate(self) -> dict[str, Any]:
        if NeoAPI is None:
            raise RuntimeError(
                "kotakneoapi (neo_api_client) is not installed in this environment"
            )

        await self.verify_egress_ip()

        def _sync_login() -> dict[str, Any]:
            client = NeoAPI(
                environment=self._settings.kotak_environment,
                access_token=None,
                neo_fin_key=self._settings.kotak_neo_fin_key or None,
                consumer_key=self._settings.kotak_consumer_key,
            )
            totp_code = generate_totp(self._settings.kotak_totp_secret)
            login_resp = client.totp_login(
                mobile_number=self._settings.kotak_mobile_number,
                ucc=self._settings.kotak_ucc,
                totp=totp_code,
            )
            validate_resp = client.totp_validate(mpin=self._settings.kotak_mpin)
            self._client = client
            return {
                "totp_login": login_resp,
                "totp_validate": validate_resp,
                "verified_ip": self._verified_ip,
            }

        result = await asyncio.to_thread(_sync_login)
        self._authenticated = True
        logger.info("kotak_neo_authenticated", ucc=self._settings.kotak_ucc)
        return result

    async def load_daily_scrip_master(self) -> int:
        if self._client is None:
            raise RuntimeError("Authenticate before loading scrip master")

        def _fetch_urls() -> dict[Exchange, str]:
            nse_cm_url = self._client.scrip_master(exchange_segment="nse_cm")
            nse_fo_url = self._client.scrip_master(exchange_segment="nse_fo")
            return {
                Exchange.NSE_CM: str(nse_cm_url or ""),
                Exchange.NSE_FO: str(nse_fo_url or ""),
            }

        urls = await asyncio.to_thread(_fetch_urls)
        return await self._scrip_master.refresh_from_urls(urls)

    async def connect_feed(self, on_tick: TickCallback) -> None:
        self._loop = asyncio.get_running_loop()
        self._on_tick = on_tick
        self._running = True

        if self._client is not None:
            self._client.on_message = self._handle_ws_message
            self._client.on_error = self._handle_ws_error
            self._client.on_close = self._handle_ws_close
            self._client.on_open = self._handle_ws_open

        self._watchdog_task = asyncio.create_task(
            self._stale_tick_watchdog(), name="kotak-stale-tick-watchdog"
        )
        logger.info("kotak_feed_connected")

    async def disconnect(self) -> None:
        self._running = False
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
        if self._client is not None:
            try:
                await asyncio.to_thread(self._client.logout)
            except Exception:
                pass
        logger.info("kotak_broker_disconnected")

    async def subscribe_ticks(self, instruments: list[Instrument]) -> None:
        if not instruments:
            return
        tokens = []
        for inst in instruments:
            key = f"{inst.exchange.value}:{inst.token}"
            self._subscribed[key] = inst
            self._last_tick_ns[key] = self._clock.now_ns()
            tokens.append(
                {
                    "instrument_token": inst.token,
                    "exchange_segment": inst.exchange.to_kotak(),
                }
            )
        if self._client is not None:
            await asyncio.to_thread(
                self._client.subscribe,
                instrument_tokens=tokens,
                isIndex=False,
                isDepth=True,
            )
        logger.info("kotak_ticks_subscribed", count=len(tokens))

    async def unsubscribe_ticks(self, instruments: list[Instrument]) -> None:
        if not instruments:
            return
        tokens = []
        for inst in instruments:
            key = f"{inst.exchange.value}:{inst.token}"
            self._subscribed.pop(key, None)
            self._last_tick_ns.pop(key, None)
            tokens.append(
                {
                    "instrument_token": inst.token,
                    "exchange_segment": inst.exchange.to_kotak(),
                }
            )
        if self._client is not None:
            await asyncio.to_thread(self._client.un_subscribe, instrument_tokens=tokens)

    def _handle_ws_open(self, *_args: Any) -> None:
        logger.info("kotak_ws_open")

    def _handle_ws_close(self, *_args: Any) -> None:
        logger.warning("kotak_ws_closed")

    def _handle_ws_error(self, error: Any) -> None:
        logger.error("kotak_ws_error", error=str(error))

    def _handle_ws_message(self, message: Any) -> None:
        """Called from Kotak Neo SDK WS thread; normalizes and schedules on uvloop."""
        if self._loop is None or self._on_tick is None:
            return
        recv_ns = time.time_ns()
        packets = message if isinstance(message, list) else [message]
        for pkt in packets:
            if not isinstance(pkt, dict):
                continue
            token = str(pkt.get("tk") or pkt.get("instrument_token") or "")
            raw_exch = str(pkt.get("e") or pkt.get("exchange_segment") or "nse_cm")
            if not token:
                continue
            try:
                exchange = Exchange.from_kotak(raw_exch)
            except ValueError:
                exchange = Exchange.NSE_CM

            key = f"{exchange.value}:{token}"
            inst = self._subscribed.get(key)
            symbol = inst.symbol if inst else str(pkt.get("ts") or token)
            ltp = float(pkt.get("ltp") or pkt.get("lp") or 0.0)
            if ltp <= 0.0:
                continue

            tick = Tick(
                token=token,
                symbol=symbol,
                exchange=exchange,
                ltp=ltp,
                ltq=int(pkt.get("ltq") or 0),
                volume=int(pkt.get("v") or pkt.get("volume") or 0),
                oi=int(pkt.get("oi") or 0),
                bid=float(pkt.get("bp") or pkt.get("bid") or ltp),
                ask=float(pkt.get("sp") or pkt.get("ask") or ltp),
                bid_qty=int(pkt.get("bq") or 0),
                ask_qty=int(pkt.get("sq") or 0),
                atp=float(pkt.get("ap") or pkt.get("atp") or ltp),
                exchange_ts_ns=int(pkt.get("ltt_ns") or recv_ns),
                recv_ts_ns=recv_ns,
            )
            self._last_tick_ns[key] = recv_ns
            self._loop.call_soon_threadsafe(
                asyncio.create_task, self._on_tick(tick)
            )

    async def _stale_tick_watchdog(self) -> None:
        threshold_ns = self._settings.broker.stale_tick_threshold_ms * 1_000_000
        backoff_sec = self._settings.broker.ws_reconnect_backoff_ms / 1000.0
        while self._running:
            await asyncio.sleep(0.5)
            if not self._clock.is_market_open() or not self._subscribed:
                continue
            now_ns = self._clock.now_ns()
            stale_keys = [
                k for k, ts in self._last_tick_ns.items() if (now_ns - ts) > threshold_ns
            ]
            if stale_keys:
                logger.warning(
                    "stale_tick_detected",
                    stale_count=len(stale_keys),
                    sample=stale_keys[:3],
                )
                if self._stale_alert_cb is not None:
                    await self._stale_alert_cb(stale_keys)
                try:
                    await self.subscribe_ticks(list(self._subscribed.values()))
                except Exception as exc:
                    logger.error("stale_resubscribe_failed", error=str(exc))
                await asyncio.sleep(backoff_sec)

    async def place_order(self, request: OrderRequest) -> dict[str, Any]:
        if request.order_type == OrderType.MARKET:
            raise ValueError(
                "SEBI MPP Guardrail Violation: Naked MKT orders are strictly prohibited"
            )
        if self._client is None:
            raise RuntimeError("KotakNeoBroker client is not authenticated")

        def _sync_place() -> dict[str, Any]:
            return self._client.place_order(
                exchange_segment=request.exchange.to_kotak(),
                product=request.product.value,
                price=f"{request.price:.2f}",
                order_type=request.order_type.value,
                quantity=str(request.quantity),
                validity=request.validity.value,
                trading_symbol=request.symbol,
                transaction_type=request.side.to_kotak(),
                amo="NO",
                disclosed_quantity=str(request.disclosed_qty),
                market_protection="0",
                pf="N",
                trigger_price=f"{request.trigger_price:.2f}" if request.trigger_price > 0 else "0",
                tag=request.tag or request.client_order_id[:20],
            )

        resp = await asyncio.to_thread(_sync_place)
        return resp if isinstance(resp, dict) else {"raw": resp}

    async def modify_order(
        self,
        broker_order_id: str,
        quantity: int,
        price: float,
        order_type: OrderType = OrderType.LIMIT,
        trigger_price: float = 0.0,
    ) -> dict[str, Any]:
        if order_type == OrderType.MARKET:
            raise ValueError("Naked MKT order modification is prohibited")
        if self._client is None:
            raise RuntimeError("KotakNeoBroker client is not authenticated")

        resp = await asyncio.to_thread(
            self._client.modify_order,
            order_id=broker_order_id,
            price=f"{price:.2f}",
            order_type=order_type.value,
            quantity=str(quantity),
            trigger_price=f"{trigger_price:.2f}" if trigger_price > 0 else "0",
            validity="DAY",
        )
        return resp if isinstance(resp, dict) else {"raw": resp}

    async def cancel_order(self, broker_order_id: str) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("KotakNeoBroker client is not authenticated")
        resp = await asyncio.to_thread(self._client.cancel_order, order_id=broker_order_id)
        return resp if isinstance(resp, dict) else {"raw": resp}

    async def get_order_book(self) -> list[dict[str, Any]]:
        if self._client is None:
            return []
        resp = await asyncio.to_thread(self._client.order_report)
        if isinstance(resp, dict):
            return list(resp.get("data", []) or [])
        return []

    async def get_trade_book(self) -> list[dict[str, Any]]:
        if self._client is None:
            return []
        resp = await asyncio.to_thread(self._client.trade_report)
        if isinstance(resp, dict):
            return list(resp.get("data", []) or [])
        return []

    async def get_positions(self) -> list[dict[str, Any]]:
        if self._client is None:
            return []
        resp = await asyncio.to_thread(self._client.positions)
        if isinstance(resp, dict):
            return list(resp.get("data", []) or [])
        return []

    async def get_margins(self) -> dict[str, Any]:
        if self._client is None:
            return {}
        resp = await asyncio.to_thread(self._client.limits)
        return resp if isinstance(resp, dict) else {}

    async def get_quote(self, exchange: Exchange, token: str) -> dict[str, Any]:
        if self._client is None:
            return {}
        resp = await asyncio.to_thread(
            self._client.quotes,
            instrument_tokens=[
                {"instrument_token": token, "exchange_segment": exchange.to_kotak()}
            ],
            quote_type="all",
        )
        return resp if isinstance(resp, dict) else {}
