from __future__ import annotations

import csv
from datetime import datetime
import io
from typing import Any

import httpx

from backend.core.logger import get_logger
from backend.core.models import Exchange, Instrument
from backend.storage.redis_store import RedisStore

logger = get_logger(__name__)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(str(val).strip())
    except (TypeError, ValueError):
        return default


class ScripMasterManager:
    """Downloads, parses, and caches Kotak Neo daily NSE CM & NSE FO scrip masters."""

    def __init__(self, redis_store: RedisStore) -> None:
        self._redis = redis_store
        self._instruments_by_symbol: dict[str, Instrument] = {}
        self._instruments_by_token: dict[str, Instrument] = {}
        self._option_chains: dict[tuple[str, str], list[Instrument]] = {}

    async def refresh_from_urls(
        self,
        csv_urls: dict[Exchange, str],
        timeout_sec: float = 15.0,
    ) -> int:
        all_instruments: list[Instrument] = []
        async with httpx.AsyncClient(http2=True, timeout=timeout_sec) as client:
            for exchange, url in csv_urls.items():
                if not url:
                    continue
                resp = await client.get(url)
                resp.raise_for_status()
                parsed = self.parse_csv_text(resp.text, exchange)
                all_instruments.extend(parsed)
                logger.info(
                    "scrip_master_parsed",
                    exchange=exchange.value,
                    count=len(parsed),
                )

        await self.load_instruments(all_instruments)
        return len(all_instruments)

    def parse_csv_text(self, csv_text: str, default_exchange: Exchange) -> list[Instrument]:
        reader = csv.DictReader(io.StringIO(csv_text))
        instruments: list[Instrument] = []

        for row in reader:
            cleaned = {
                (k.strip() if k else ""): (v.strip() if v else "")
                for k, v in row.items()
            }
            token = cleaned.get("pSymbol") or cleaned.get("pScripRefKey") or ""
            trading_symbol = (
                cleaned.get("pTrdSymbol")
                or cleaned.get("pTradingSymbol")
                or cleaned.get("pSymbolName")
                or ""
            )
            if not token or not trading_symbol:
                continue

            raw_exch = cleaned.get("pExchSeg", "").upper()
            try:
                exchange = Exchange.from_kotak(raw_exch) if raw_exch else default_exchange
            except ValueError:
                exchange = default_exchange

            symbol_name = (
                cleaned.get("pSymbolName")
                or trading_symbol.split("-")[0]
                or trading_symbol
            )
            inst_type = cleaned.get("pInstType") or (
                "EQ" if exchange in {Exchange.NSE_CM, Exchange.BSE_CM} else "FUTIDX"
            )
            lot_size = max(1, _safe_int(cleaned.get("lLotSize"), 1))
            tick_raw = _safe_float(cleaned.get("dTickSize"), 0.05)
            # Kotak CSV often stores tick size in paise (e.g., 5 -> 0.05) or rupees
            tick_size = tick_raw / 100.0 if tick_raw >= 1.0 else (tick_raw or 0.05)
            freeze_qty = max(lot_size, _safe_int(cleaned.get("lFreezeQty"), 100000))

            strike_raw = _safe_float(cleaned.get("dStrikePrice"), 0.0)
            # Kotak FO CSV sometimes scales strike by 100
            strike = strike_raw / 100.0 if strike_raw > 100_000 else strike_raw
            opt_type = cleaned.get("pOptionType") or None
            if opt_type not in {"CE", "PE"}:
                opt_type = None

            expiry = cleaned.get("pExpiryDate") or cleaned.get("lExpiryDate") or None

            instruments.append(
                Instrument(
                    exchange=exchange,
                    token=str(token),
                    symbol=symbol_name,
                    trading_symbol=trading_symbol,
                    instrument_type=inst_type,
                    lot_size=lot_size,
                    tick_size=round(tick_size, 4),
                    freeze_qty=freeze_qty,
                    expiry=expiry,
                    strike=strike,
                    option_type=opt_type,
                    underlying=symbol_name,
                )
            )
        return instruments

    async def load_instruments(self, instruments: list[Instrument]) -> None:
        self._instruments_by_symbol.clear()
        self._instruments_by_token.clear()
        self._option_chains.clear()

        for inst in instruments:
            self._instruments_by_symbol[f"{inst.exchange.value}:{inst.trading_symbol}"] = inst
            self._instruments_by_symbol.setdefault(inst.trading_symbol, inst)
            self._instruments_by_symbol.setdefault(inst.symbol, inst)
            self._instruments_by_token[f"{inst.exchange.value}:{inst.token}"] = inst
            self._instruments_by_token.setdefault(inst.token, inst)

            if inst.option_type in {"CE", "PE"} and inst.expiry:
                key = (inst.underlying.upper(), inst.expiry)
                self._option_chains.setdefault(key, []).append(inst)

        await self._redis.set_scrip_bulk(instruments)

    async def get_by_symbol(
        self, symbol: str, exchange: Exchange | None = None
    ) -> Instrument | None:
        key = f"{exchange.value}:{symbol}" if exchange else symbol
        if key in self._instruments_by_symbol:
            return self._instruments_by_symbol[key]
        return await self._redis.get_instrument_by_symbol(key)

    async def get_by_token(
        self, token: str, exchange: Exchange | None = None
    ) -> Instrument | None:
        key = f"{exchange.value}:{token}" if exchange else token
        if key in self._instruments_by_token:
            return self._instruments_by_token[key]
        return await self._redis.get_instrument_by_token(key)

    async def get_freeze_qty(self, symbol: str, default: int = 100000) -> int:
        inst = await self.get_by_symbol(symbol)
        return inst.freeze_qty if inst else default

    def available_expiries(self, underlying: str) -> list[str]:
        u = underlying.upper()
        expiries = {exp for (sym, exp) in self._option_chains if sym == u}
        def _sort_key(exp_str: str) -> tuple[int, str]:
            for fmt in ("%d%b%y", "%Y-%m-%d", "%d-%b-%Y", "%d%b%Y"):
                try:
                    return (0, datetime.strptime(exp_str, fmt).strftime("%Y-%m-%d"))
                except ValueError:
                    continue
            return (1, exp_str)

        return sorted(expiries, key=_sort_key)

    async def resolve_atm_option(
        self,
        underlying: str,
        spot_price: float,
        option_type: str,
        expiry: str | None = None,
        strike_steps: int = 0,
    ) -> Instrument | None:
        """Find nearest ATM (or +/- strike_steps ITM/OTM) option contract."""
        u = underlying.upper()
        opt = option_type.upper()
        if opt not in {"CE", "PE"}:
            raise ValueError(f"option_type must be CE or PE, got {option_type}")

        chosen_expiry = expiry
        if not chosen_expiry:
            exps = self.available_expiries(u)
            if not exps:
                return None
            chosen_expiry = exps[0]

        chain = self._option_chains.get((u, chosen_expiry))
        if chain is None:
            chain = await self._redis.get_option_chain(u, chosen_expiry)
        filtered = sorted(
            [c for c in chain if c.option_type == opt],
            key=lambda c: c.strike,
        )
        if not filtered:
            return None

        atm_idx = min(
            range(len(filtered)),
            key=lambda i: abs(filtered[i].strike - spot_price),
        )
        target_idx = max(0, min(len(filtered) - 1, atm_idx + strike_steps))
        return filtered[target_idx]
