from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, time
import math
import signal
import sys
from typing import Any
import uuid

import uvicorn

from backend.api.server import create_app
from backend.api.telegram import TelegramNotifier
from backend.backtest.charges import IndianChargesCalculator, SegmentType
from backend.backtest.paper_broker import PaperBroker
from backend.broker.base import BrokerInterface
from backend.broker.kotak_neo import KotakNeoBroker
from backend.broker.scrip_master import ScripMasterManager
from backend.core.clock import IST, MarketClock
from backend.core.config import AppSettings, load_settings
from backend.core.logger import MicrosecondProfiler, configure_logging, get_logger
from backend.core.models import (
    Exchange,
    Instrument,
    LatencyMetric,
    OrderState,
    Position,
    ProductType,
    RegimeType,
    Side,
    Tick,
)
from backend.engine.regime import RegimeDetector
from backend.engine.ring_buffer import MultiTimeframeBarManager
from backend.engine.strategy import (
    BaseStrategy,
    ORB_VWAP_Momentum,
    VWAP_MeanReversion,
    VWAP_Pullback,
)
from backend.execution.order_manager import OrderManager
from backend.execution.trailing_stop import TrailingStopManager
from backend.risk.firewall import RiskFirewall
from backend.risk.rate_limiter import MPPCalculator, TokenBucketRateLimiter
from backend.risk.reconciler import PositionOrderReconciler
from backend.storage.redis_store import RedisStore
from backend.storage.tsdb_writer import TSDBWriter

try:
    import uvloop
except ImportError:  # pragma: no cover
    uvloop = None  # type: ignore[assignment]

logger = get_logger(__name__)


class TradingEngineRuntime:
    """Top-level async orchestrator wiring Broker, Engine, Risk, Execution & API."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.clock = MarketClock(settings.schedule)
        self.profiler = MicrosecondProfiler()
        self.redis_store = RedisStore(
            redis_url=settings.redis_url,
            tick_ttl_sec=settings.storage.redis_tick_ttl_sec,
        )
        self.tsdb_writer = TSDBWriter(
            dsn=settings.timescale_dsn,
            batch_size=settings.storage.tsdb_batch_size,
            flush_interval_ms=settings.storage.tsdb_flush_interval_ms,
        )
        self.scrip_master = ScripMasterManager(self.redis_store)
        self.telegram = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            enabled=settings.telegram_enabled,
        )

        self.broker: BrokerInterface
        if settings.trading_mode.lower() == "live":
            self.broker = KotakNeoBroker(settings, self.clock, self.scrip_master)
        else:
            self.broker = PaperBroker(
                clock=self.clock,
                initial_cash=settings.risk.total_capital_inr,
                expected_ip=settings.aws_expected_static_ip or "127.0.0.1",
            )

        self.bars_mgr = MultiTimeframeBarManager(
            capacity=settings.storage.ring_buffer_capacity
        )
        self.regime_detector = RegimeDetector(settings.strategies.regime_detector)
        self.strategies: list[BaseStrategy] = [
            ORB_VWAP_Momentum(settings.strategies.orb_vwap_momentum),
            VWAP_MeanReversion(settings.strategies.vwap_mean_reversion),
            VWAP_Pullback(settings.strategies.vwap_pullback),
        ]

        self.mpp_calc = MPPCalculator(
            buffer_pct=settings.risk.mpp_buffer_pct,
            default_tick_size=settings.execution.default_tick_size,
        )
        self.rate_limiter = TokenBucketRateLimiter(
            redis_store=self.redis_store,
            max_ops=settings.risk.max_orders_per_second,
        )
        self.risk_firewall = RiskFirewall(
            config=settings.risk,
            clock=self.clock,
            redis_store=self.redis_store,
            mpp_calc=self.mpp_calc,
        )
        self.order_manager = OrderManager(
            broker=self.broker,
            risk_firewall=self.risk_firewall,
            rate_limiter=self.rate_limiter,
            redis_store=self.redis_store,
            tsdb_writer=self.tsdb_writer,
            clock=self.clock,
            exec_config=settings.execution,
            profiler=self.profiler,
            algo_tag=settings.sebi_algo_tag,
        )
        self.trailing_stop = TrailingStopManager(
            order_manager=self.order_manager,
            clock=self.clock,
            exec_config=settings.execution,
            mpp_calc=self.mpp_calc,
            alert_cb=self.telegram.send,
        )

        self.positions: dict[str, Position] = {}
        self.instruments: dict[str, Instrument] = {}
        self.latest_ticks: dict[str, Tick] = {}
        self.symbol_regimes: dict[str, str] = {}
        self.recent_signals: deque[dict[str, Any]] = deque(maxlen=100)
        self._pending_entry_meta: dict[str, tuple[float, float, float, str]] = {}
        self._charges_calc = IndianChargesCalculator()

        self.realized_gross_pnl = 0.0
        self.total_charges_inr = 0.0
        self.realized_net_pnl = 0.0
        self.trade_count = 0
        self.win_count = 0
        self.verified_ip = ""

        self.reconciler = PositionOrderReconciler(
            broker=self.broker,
            order_manager=self.order_manager,
            risk_firewall=self.risk_firewall,
            clock=self.clock,
            open_positions=self.positions,
            interval_sec=settings.broker.reconcile_interval_sec,
            alert_cb=self.telegram.send,
        )

        self._paper_sim_task: asyncio.Task[None] | None = None
        self._eod_task: asyncio.Task[None] | None = None
        self._running = False

        self.order_manager.set_fill_callback(self._on_order_fill)
        self.risk_firewall.set_flatten_callback(
            lambda reason: self.trailing_stop.flatten_all_positions(
                positions=self.positions,
                instruments=self.instruments,
                latest_ticks=self.latest_ticks,
                reason=reason,
            )
        )
        if isinstance(self.broker, PaperBroker):
            self.broker.set_order_fill_callback(self._on_paper_resting_fill)

    async def _on_paper_resting_fill(self, ord_rec: dict[str, Any]) -> None:
        from backend.core.models import OrderStatus

        boid = str(ord_rec.get("nOrdNo") or "")
        if not boid:
            return
        await self.order_manager.apply_broker_update(
            boid,
            OrderStatus.FILLED,
            filled_qty=int(ord_rec.get("fldQty") or ord_rec.get("qty") or 0),
            avg_fill_price=float(ord_rec.get("avgPrc") or ord_rec.get("prc") or 0.0),
        )

    async def start(self) -> None:
        self._running = True
        await self.redis_store.connect()
        await self.tsdb_writer.start()
        self.telegram.start()

        # Daily Bootstrap: IP Verification -> Auth -> Scrip Master -> Subscribe
        self.verified_ip = await self.broker.verify_egress_ip()
        self.order_manager.set_source_ip(self.verified_ip)
        await self.broker.authenticate()

        if isinstance(self.broker, KotakNeoBroker):
            self.broker.set_stale_alert_callback(
                lambda keys: self.telegram.send(f"⚠️ Stale Kotak feed for: {keys[:5]}")
            )
            await self.broker.load_daily_scrip_master()

        for sym_cfg in self.settings.universe:
            exch = Exchange(sym_cfg.exchange)
            inst = await self.scrip_master.get_by_symbol(sym_cfg.trading_symbol, exch)
            if inst is None:
                inst = Instrument(
                    exchange=exch,
                    token=sym_cfg.token or str(abs(hash(sym_cfg.trading_symbol)) % 90000 + 1000),
                    symbol=sym_cfg.symbol,
                    trading_symbol=sym_cfg.trading_symbol,
                    lot_size=sym_cfg.lot_size,
                    tick_size=sym_cfg.tick_size,
                    freeze_qty=sym_cfg.freeze_qty,
                )
            self.instruments[inst.trading_symbol] = inst
            self.instruments[inst.symbol] = inst

        unique_insts = list({i.token: i for i in self.instruments.values()}.values())
        await self.broker.connect_feed(self.on_tick)
        await self.broker.subscribe_ticks(unique_insts)

        self.reconciler.start()
        self.trailing_stop.start_square_off_scheduler(
            positions=self.positions,
            instruments=self.instruments,
            latest_ticks=self.latest_ticks,
        )
        self._eod_task = asyncio.create_task(self._eod_scheduler(), name="eod-scheduler")

        if isinstance(self.broker, PaperBroker) and self.settings.trading_mode == "paper":
            self._paper_sim_task = asyncio.create_task(
                self._paper_tick_generator(unique_insts), name="paper-tick-sim"
            )

        await self.telegram.send(
            f"🚀 *Kotak Algo Engine Started*\nMode: `{self.settings.trading_mode}` | IP: `{self.verified_ip}` | Symbols: `{len(unique_insts)}`"
        )
        logger.info("trading_engine_started", mode=self.settings.trading_mode, ip=self.verified_ip)

    async def stop(self) -> None:
        self._running = False
        for task in (self._paper_sim_task, self._eod_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await self.trailing_stop.stop()
        await self.reconciler.stop()
        await self.broker.disconnect()
        await self.telegram.stop()
        await self.tsdb_writer.stop()
        await self.redis_store.close()
        logger.info("trading_engine_stopped")

    async def on_tick(self, tick: Tick) -> None:
        t0 = self.profiler.start()
        self.latest_ticks[tick.symbol] = tick
        self.tsdb_writer.enqueue_tick(tick)
        await self.redis_store.set_tick(tick)

        inst = self.instruments.get(tick.symbol)
        if inst is None:
            return

        pos = self.positions.get(inst.trading_symbol) or self.positions.get(tick.symbol)
        if pos is not None:
            await self.trailing_stop.on_tick(tick, pos, inst, self.positions)

        closed_bars = self.bars_mgr.on_tick(tick)
        for bar in closed_bars:
            self.tsdb_writer.enqueue_bar(bar)
            buf = self.bars_mgr.get_buffer(bar.symbol, bar.timeframe_sec)
            if buf is not None and len(buf) >= 30:
                arr = buf.to_arrays()
                reg = self.regime_detector.classify(
                    arr["high"], arr["low"], arr["close"], arr["volume"]
                )
                self.symbol_regimes[bar.symbol] = reg.regime.value

            has_pos = (
                inst.trading_symbol in self.positions
                and self.positions[inst.trading_symbol].quantity > 0
            )
            for strat in self.strategies:
                sig = strat.on_bar(
                    bar=bar,
                    bars_mgr=self.bars_mgr,
                    regime_detector=self.regime_detector,
                    clock=self.clock,
                    has_open_position=has_pos,
                    exchange=inst.exchange,
                )
                if sig is not None:
                    self.recent_signals.appendleft(
                        {
                            "signal_id": sig.signal_id,
                            "strategy_id": sig.strategy_id,
                            "symbol": sig.symbol,
                            "action": sig.action.value,
                            "price": sig.reference_price,
                            "stop_loss": sig.stop_loss,
                            "target": sig.target,
                            "regime": sig.regime.value,
                            "reason": sig.reason,
                            "ts_ns": sig.ts_ns,
                        }
                    )
                    self._pending_entry_meta[inst.trading_symbol] = (
                        sig.stop_loss,
                        sig.target,
                        sig.atr,
                        sig.reason,
                    )
                    await self.order_manager.execute_signal(
                        signal=sig,
                        instrument=inst,
                        latest_tick=tick,
                        open_positions=self.positions,
                        product=ProductType(self.settings.broker.default_product),
                    )
                    break

        dur_us = self.profiler.stop("tick_to_decision_us", t0)
        self.tsdb_writer.enqueue_latency(
            LatencyMetric(
                stage="tick_to_decision_us",
                trace_id=tick.token,
                duration_us=dur_us,
                ts_ns=tick.recv_ts_ns,
                symbol=tick.symbol,
            )
        )

    async def _on_order_fill(self, order: OrderState) -> None:
        req = order.request
        sym = req.symbol
        fill_px = order.avg_fill_price or req.price
        pos = self.positions.get(sym)

        if pos is None or pos.quantity == 0:
            sl, tgt, atr, _ = self._pending_entry_meta.pop(sym, (0.0, 0.0, 0.0, ""))
            risk_r = abs(fill_px - sl) if sl > 0 else 0.0
            new_pos = Position(
                symbol=sym,
                token=req.token,
                exchange=req.exchange,
                product=req.product,
                side=req.side,
                quantity=order.filled_qty,
                avg_entry_price=fill_px,
                ltp=fill_px,
                strategy_id=req.strategy_id,
                stop_loss=sl,
                target=tgt,
                initial_risk_r=risk_r,
                atr=atr,
                opened_ts_ns=order.filled_ts_ns,
                updated_ts_ns=order.filled_ts_ns,
            )
            self.positions[sym] = new_pos
            await self.redis_store.set_position(new_pos)
            inst = self.instruments.get(sym)
            if inst is not None:
                await self.trailing_stop.arm_protective_stop(new_pos, inst)
            await self.telegram.send(
                f"📈 *FILLED {req.side.value}* `{sym}` x `{order.filled_qty}` @ `₹{fill_px:.2f}`\nSL: `₹{sl:.2f}` | TGT: `₹{tgt:.2f}`"
            )
            return

        if req.side != pos.side:
            closed_qty = min(pos.quantity, order.filled_qty)
            is_long = pos.side == Side.BUY
            buy_px = pos.avg_entry_price if is_long else fill_px
            sell_px = fill_px if is_long else pos.avg_entry_price
            gross = (sell_px - buy_px) * closed_qty
            seg = (
                SegmentType.EQUITY_OPTIONS
                if req.exchange == Exchange.NSE_FO
                else SegmentType.EQUITY_INTRADAY
            )
            cb = self._charges_calc.calculate(seg, closed_qty, buy_px, sell_px)
            net = round(gross - cb.total_charges, 2)

            self.realized_gross_pnl += gross
            self.total_charges_inr += cb.total_charges
            self.realized_net_pnl += net
            self.trade_count += 1
            if net > 0:
                self.win_count += 1
            self.risk_firewall.update_realized_pnl(self.realized_net_pnl)
            self.risk_firewall.record_trade_result(net, order.filled_ts_ns)

            pos.quantity -= closed_qty
            await self.redis_store.set_position(pos)
            if pos.quantity <= 0:
                if pos.sl_order_id and pos.sl_order_id != order.client_order_id:
                    await self.order_manager.cancel_order(pos.sl_order_id)
                self.positions.pop(sym, None)

            await self.telegram.send(
                f"💰 *EXITED* `{sym}` x `{closed_qty}` @ `₹{fill_px:.2f}`\nNet P&L: `₹{net:,.2f}` (Charges: `₹{cb.total_charges:.2f}`)"
            )

    async def _eod_scheduler(self) -> None:
        sent_date = None
        while self._running:
            await asyncio.sleep(5.0)
            now_ist = self.clock.now_ist()
            if (
                self.clock.is_trading_day(now_ist.date())
                and now_ist.time() >= self.clock.eod_report_time
                and sent_date != now_ist.date()
            ):
                sent_date = now_ist.date()
                win_rate = (self.win_count / self.trade_count * 100.0) if self.trade_count else 0.0
                await self.telegram.send_eod_report(
                    date_str=now_ist.date().isoformat(),
                    gross_pnl=self.realized_gross_pnl,
                    charges=self.total_charges_inr,
                    net_pnl=self.realized_net_pnl,
                    total_trades=self.trade_count,
                    win_rate=win_rate,
                )

    async def _paper_tick_generator(self, instruments: list[Instrument]) -> None:
        """Generates smooth synthetic intraday ticks when running in standalone paper mode."""
        assert isinstance(self.broker, PaperBroker)
        base_prices = {
            "RELIANCE": 2950.0,
            "HDFCBANK": 1720.0,
            "ICICIBANK": 1280.0,
            "INFY": 1860.0,
            "TCS": 4120.0,
            "SBIN": 825.0,
        }
        prices = {i.symbol: base_prices.get(i.symbol, 1000.0) for i in instruments}
        volumes = {i.symbol: 100_000 for i in instruments}
        step = 0
        while self._running:
            step += 1
            now_ns = self.clock.now_ns()
            for idx, inst in enumerate(instruments):
                px = prices[inst.symbol]
                drift = math.sin((step + idx * 5) * 0.15) * 0.0012
                px = max(10.0, round(round((px * (1.0 + drift)) / 0.05) * 0.05, 2))
                prices[inst.symbol] = px
                volumes[inst.symbol] += 250 + (step % 7) * 50
                tick = Tick(
                    token=inst.token,
                    symbol=inst.symbol,
                    exchange=inst.exchange,
                    ltp=px,
                    ltq=50,
                    volume=volumes[inst.symbol],
                    oi=0,
                    bid=round(px - 0.05, 2),
                    ask=round(px + 0.05, 2),
                    bid_qty=200,
                    ask_qty=200,
                    atp=px,
                    exchange_ts_ns=now_ns,
                    recv_ts_ns=now_ns,
                )
                await self.broker.ingest_tick(tick)
            await asyncio.sleep(0.5)

    def serialized_positions(self) -> list[dict[str, Any]]:
        return [
            {
                "symbol": p.symbol,
                "side": p.side.value,
                "quantity": p.quantity,
                "avg_entry_price": p.avg_entry_price,
                "ltp": p.ltp,
                "unrealized_pnl": round(p.unrealized_pnl, 2),
                "stop_loss": p.stop_loss,
                "target": p.target,
                "breakeven_armed": p.breakeven_armed,
                "trailing_active": p.trailing_active,
                "strategy_id": p.strategy_id,
            }
            for p in self.positions.values()
            if p.quantity > 0
        ]

    def serialized_orders(self) -> list[dict[str, Any]]:
        return [
            {
                "client_order_id": o.client_order_id,
                "broker_order_id": o.broker_order_id,
                "symbol": o.request.symbol,
                "side": o.request.side.value,
                "order_type": o.request.order_type.value,
                "quantity": o.request.quantity,
                "price": o.request.price,
                "status": o.status.value,
                "filled_qty": o.filled_qty,
                "avg_fill_price": o.avg_fill_price,
                "strategy_id": o.request.strategy_id,
                "rejection_reason": o.rejection_reason,
                "last_update_ns": o.last_update_ns,
            }
            for o in reversed(self.order_manager.all_orders()[-100:])
        ]

    async def snapshot_state(self) -> dict[str, Any]:
        ks_active, ks_reason = await self.redis_store.is_kill_switch_active()
        unrealized = round(sum(p.unrealized_pnl for p in self.positions.values()), 2)
        return {
            "ts_ist": self.clock.now_ist().isoformat(),
            "mode": self.settings.trading_mode,
            "market_phase": self.clock.current_phase().value,
            "verified_ip": self.verified_ip,
            "kill_switch": {"active": ks_active, "reason": ks_reason},
            "pnl": {
                "capital": self.settings.risk.total_capital_inr,
                "realized_gross": round(self.realized_gross_pnl, 2),
                "charges": round(self.total_charges_inr, 2),
                "realized_net": round(self.realized_net_pnl, 2),
                "unrealized": unrealized,
                "total_net": round(self.realized_net_pnl + unrealized, 2),
                "trade_count": self.trade_count,
                "win_count": self.win_count,
            },
            "budget": {
                "notional_cap": self.risk_firewall.effective_notional_cap(),
                "deployed_notional": round(self.risk_firewall.deployed_notional(self.positions), 2),
                "remaining_budget": round(self.risk_firewall.remaining_budget_inr(self.positions), 2),
                "trades_today": self.risk_firewall._trades_today,
                "max_trades_per_day": self.settings.risk.max_trades_per_day,
                "consecutive_losses": self.risk_firewall._consecutive_losses,
            },
            "strategies": [
                {"strategy_id": s.strategy_id, "enabled": s.enabled}
                for s in self.strategies
            ],
            "ticks": {
                sym: {
                    "ltp": t.ltp,
                    "bid": t.bid,
                    "ask": t.ask,
                    "volume": t.volume,
                    "regime": self.symbol_regimes.get(sym, RegimeType.CHOP_NO_TRADE.value),
                }
                for sym, t in self.latest_ticks.items()
            },
            "positions": self.serialized_positions(),
            "orders": self.serialized_orders(),
            "signals": list(self.recent_signals)[:25],
            "latency": self.profiler.summary(),
            "reconciler_ok": self.reconciler.last_reconcile_ok,
        }


async def run_platform() -> None:
    settings = load_settings()
    configure_logging(settings.log_level)

    runtime = TradingEngineRuntime(settings)
    app = create_app(runtime)
    await runtime.start()

    uvi_cfg = uvicorn.Config(
        app=app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
        loop="none",
    )
    server = uvicorn.Server(uvi_cfg)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: setattr(server, "should_exit", True))
        except NotImplementedError:
            pass

    try:
        await server.serve()
    finally:
        await runtime.stop()


def main() -> None:
    if uvloop is not None and sys.platform != "win32":
        uvloop.install()
    asyncio.run(run_platform())


if __name__ == "__main__":
    main()
