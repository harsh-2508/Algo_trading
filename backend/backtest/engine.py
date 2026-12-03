from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from backend.backtest.charges import (
    ChargeBreakdown,
    ChargeRates,
    IndianChargesCalculator,
    SegmentType,
)
from backend.backtest.paper_broker import PaperBroker
from backend.core.clock import MarketClock
from backend.core.config import AppSettings
from backend.core.models import (
    Instrument,
    OrderState,
    OrderStatus,
    Position,
    ProductType,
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
from backend.storage.redis_store import RedisStore
from backend.storage.tsdb_writer import TSDBWriter


@dataclass(frozen=True, slots=True)
class BacktestTrade:
    symbol: str
    strategy_id: str
    side: str
    quantity: int
    entry_price: float
    exit_price: float
    entry_ts_ns: int
    exit_ts_ns: int
    gross_pnl: float
    charges: ChargeBreakdown
    net_pnl: float
    reason: str
    r_multiple: float = 0.0


@dataclass(slots=True)
class BacktestReport:
    starting_capital: float
    ending_capital: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    gross_pnl: float
    total_charges: float
    net_pnl: float
    max_drawdown_inr: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    expectancy_inr: float = 0.0
    expectancy_r: float = 0.0
    avg_win_inr: float = 0.0
    avg_loss_inr: float = 0.0
    payoff_ratio: float = 0.0
    risk_rejected_count: int = 0
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: list[dict[str, Any]] = field(default_factory=list)


class BacktestEngine:
    """Event-driven simulator reusing live Strategy, RiskFirewall, OrderManager & Charges."""

    def __init__(
        self,
        settings: AppSettings,
        strategies: list[BaseStrategy] | None = None,
        segment: SegmentType = SegmentType.EQUITY_INTRADAY,
        charge_rates: ChargeRates | None = None,
    ) -> None:
        self._settings = settings
        self._segment = segment
        self._clock = MarketClock(settings.schedule)
        self._redis = RedisStore()
        self._tsdb = TSDBWriter(dsn=settings.timescale_dsn)
        self._charges = IndianChargesCalculator(rates=charge_rates)

        self._bars_mgr = MultiTimeframeBarManager(
            capacity=settings.storage.ring_buffer_capacity
        )
        self._regime = RegimeDetector(settings.strategies.regime_detector)
        self._strategies: list[BaseStrategy] = strategies or [
            ORB_VWAP_Momentum(settings.strategies.orb_vwap_momentum),
            VWAP_MeanReversion(settings.strategies.vwap_mean_reversion),
            VWAP_Pullback(settings.strategies.vwap_pullback),
        ]

        self._paper_broker = PaperBroker(
            clock=self._clock,
            initial_cash=settings.risk.total_capital_inr,
        )
        self._mpp = MPPCalculator(
            buffer_pct=settings.risk.mpp_buffer_pct,
            default_tick_size=settings.execution.default_tick_size,
        )
        self._limiter = TokenBucketRateLimiter(
            redis_store=self._redis,
            max_ops=settings.risk.max_orders_per_second,
        )
        self._risk = RiskFirewall(
            config=settings.risk,
            clock=self._clock,
            redis_store=self._redis,
            mpp_calc=self._mpp,
        )
        self._order_mgr = OrderManager(
            broker=self._paper_broker,
            risk_firewall=self._risk,
            rate_limiter=self._limiter,
            redis_store=self._redis,
            tsdb_writer=self._tsdb,
            clock=self._clock,
            exec_config=settings.execution,
        )
        self._trailing = TrailingStopManager(
            order_manager=self._order_mgr,
            clock=self._clock,
            exec_config=settings.execution,
            mpp_calc=self._mpp,
        )

        self._positions: dict[str, Position] = {}
        self._instruments: dict[str, Instrument] = {}
        self._latest_ticks: dict[str, Tick] = {}
        self._pending_meta: dict[str, tuple[float, float, float, str]] = {}
        self._trades: list[BacktestTrade] = []
        self._equity_curve: list[dict[str, Any]] = []
        self._realized_net_pnl = 0.0
        self._daily_realized_net_pnl = 0.0

        self._order_mgr.set_fill_callback(self._on_order_filled)
        self._paper_broker.set_order_fill_callback(self._on_paper_resting_fill)
        self._risk.set_flatten_callback(
            lambda reason: self._trailing.flatten_all_positions(
                self._positions, self._instruments, self._latest_ticks, reason
            )
        )

    async def _on_paper_resting_fill(self, ord_rec: dict[str, Any]) -> None:
        boid = str(ord_rec.get("nOrdNo") or "")
        if not boid:
            return
        await self._order_mgr.apply_broker_update(
            boid,
            OrderStatus.FILLED,
            filled_qty=int(ord_rec.get("fldQty") or ord_rec.get("qty") or 0),
            avg_fill_price=float(ord_rec.get("avgPrc") or ord_rec.get("prc") or 0.0),
        )

    async def _on_order_filled(self, order: OrderState) -> None:
        req = order.request
        sym = req.symbol
        fill_px = order.avg_fill_price or req.price
        pos = self._positions.get(sym)

        if pos is None or pos.quantity == 0:
            sl, tgt, atr, reason = self._pending_meta.pop(sym, (0.0, 0.0, 0.0, ""))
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
            self._positions[sym] = new_pos
            inst = self._instruments.get(sym)
            if inst is not None:
                await self._trailing.arm_protective_stop(new_pos, inst)
            return

        # Closing existing position
        if req.side != pos.side:
            closed_qty = min(pos.quantity, order.filled_qty)
            is_long = pos.side == Side.BUY
            buy_px = pos.avg_entry_price if is_long else fill_px
            sell_px = fill_px if is_long else pos.avg_entry_price
            gross = (sell_px - buy_px) * closed_qty
            cb = self._charges.calculate(
                segment=self._segment,
                quantity=closed_qty,
                buy_price=buy_px,
                sell_price=sell_px,
            )
            net = round(gross - cb.total_charges, 2)
            self._realized_net_pnl += net
            self._daily_realized_net_pnl += net
            self._risk.update_realized_pnl(self._daily_realized_net_pnl)
            self._risk.record_trade_result(net, order.filled_ts_ns)

            init_risk_inr = pos.initial_risk_r * closed_qty
            r_mult = round(net / init_risk_inr, 3) if init_risk_inr > 0 else 0.0

            self._trades.append(
                BacktestTrade(
                    symbol=sym,
                    strategy_id=pos.strategy_id,
                    side=pos.side.value,
                    quantity=closed_qty,
                    entry_price=pos.avg_entry_price,
                    exit_price=fill_px,
                    entry_ts_ns=pos.opened_ts_ns,
                    exit_ts_ns=order.filled_ts_ns,
                    gross_pnl=round(gross, 2),
                    charges=cb,
                    net_pnl=net,
                    reason=req.tag or "EXIT",
                    r_multiple=r_mult,
                )
            )
            pos.quantity -= closed_qty
            if pos.quantity <= 0:
                if pos.sl_order_id and pos.sl_order_id != order.client_order_id:
                    await self._order_mgr.cancel_order(pos.sl_order_id)
                self._positions.pop(sym, None)

    async def run(
        self,
        ticks: list[Tick],
        instruments: dict[str, Instrument],
    ) -> BacktestReport:
        self._instruments = dict(instruments)
        for inst in list(instruments.values()):
            self._instruments[inst.symbol] = inst
            self._instruments[inst.trading_symbol] = inst
        unique_insts = list({i.token: i for i in self._instruments.values()}.values())
        await self._paper_broker.subscribe_ticks(unique_insts)

        async def _on_tick(tick: Tick) -> None:
            inst = self._instruments.get(tick.symbol)
            if inst is None:
                return
            self._latest_ticks[tick.symbol] = tick
            self._latest_ticks[inst.trading_symbol] = tick

            pos = self._positions.get(inst.trading_symbol) or self._positions.get(tick.symbol)
            if pos is not None:
                await self._trailing.on_tick(tick, pos, inst, self._positions)

            if self._clock.is_square_off_time(tick.recv_ts_ns) and not self._trailing._square_off_done_today:
                self._trailing._square_off_done_today = True
                await self._trailing.flatten_all_positions(
                    self._positions, self._instruments, self._latest_ticks, "BACKTEST_1512_SQUAREOFF"
                )

            closed_bars = self._bars_mgr.on_tick(tick)
            for bar in closed_bars:
                has_pos = (
                    inst.trading_symbol in self._positions
                    and self._positions[inst.trading_symbol].quantity > 0
                ) or (
                    bar.symbol in self._positions and self._positions[bar.symbol].quantity > 0
                )
                for strat in self._strategies:
                    sig = strat.on_bar(
                        bar=bar,
                        bars_mgr=self._bars_mgr,
                        regime_detector=self._regime,
                        clock=self._clock,
                        has_open_position=has_pos,
                        exchange=inst.exchange,
                    )
                    if sig is not None:
                        self._pending_meta[inst.trading_symbol] = (
                            sig.stop_loss,
                            sig.target,
                            sig.atr,
                            sig.reason,
                        )
                        await self._order_mgr.execute_signal(
                            signal=sig,
                            instrument=inst,
                            latest_tick=tick,
                            open_positions=self._positions,
                            product=ProductType.MIS,
                        )
                        break

        await self._paper_broker.connect_feed(_on_tick)

        prev_day = None
        for idx, tick in enumerate(ticks):
            cur_day = self._clock.dt_ist_from_ns(tick.recv_ts_ns).date()
            if prev_day is not None and cur_day != prev_day:
                if self._positions:
                    await self._trailing.flatten_all_positions(
                        self._positions, self._instruments, self._latest_ticks, "EOD_ROLLOVER_FLATTEN"
                    )
                self._bars_mgr.reset_daily()
                self._trailing.reset_daily()
                self._daily_realized_net_pnl = 0.0
                self._risk.reset_daily()
                await self._risk.reset_kill_switch()
                for s in self._strategies:
                    s.reset_daily()
            self._clock.set_simulated_ns(tick.recv_ts_ns)
            prev_day = cur_day

            await self._paper_broker.ingest_tick(tick)

            if idx % 20 == 0 or idx == len(ticks) - 1:
                unrealized = sum(p.unrealized_pnl for p in self._positions.values())
                eq = self._settings.risk.total_capital_inr + self._realized_net_pnl + unrealized
                self._equity_curve.append({"ts_ns": tick.recv_ts_ns, "equity": round(eq, 2)})

        # Flatten any leftover positions at end of backtest
        if self._positions:
            await self._trailing.flatten_all_positions(
                self._positions, self._instruments, self._latest_ticks, "END_OF_BACKTEST"
            )

        self._clock.set_simulated_ns(None)
        return self._compile_report()

    def _compile_report(self) -> BacktestReport:
        start_cap = self._settings.risk.total_capital_inr
        gross = round(sum(t.gross_pnl for t in self._trades), 2)
        charges = round(sum(t.charges.total_charges for t in self._trades), 2)
        net = round(sum(t.net_pnl for t in self._trades), 2)

        wins = [t for t in self._trades if t.net_pnl > 0]
        losses = [t for t in self._trades if t.net_pnl <= 0]
        win_rate = (len(wins) / len(self._trades) * 100.0) if self._trades else 0.0

        gross_win = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        avg_win = (gross_win / len(wins)) if wins else 0.0
        avg_loss = (-gross_loss / len(losses)) if losses else 0.0
        payoff_ratio = (avg_win / abs(avg_loss)) if avg_loss < 0 else (99.0 if avg_win > 0 else 0.0)
        expectancy_inr = (net / len(self._trades)) if self._trades else 0.0
        expectancy_r = (
            float(np.mean([t.r_multiple for t in self._trades])) if self._trades else 0.0
        )
        risk_rejected_cnt = sum(
            1 for o in self._order_mgr.all_orders() if o.status == OrderStatus.RISK_REJECTED
        )

        max_dd = 0.0
        max_dd_pct = 0.0
        peak = start_cap
        for pt in self._equity_curve:
            eq = pt["equity"]
            if eq > peak:
                peak = eq
            dd = peak - eq
            if dd > max_dd:
                max_dd = dd
                max_dd_pct = (dd / peak * 100.0) if peak > 0 else 0.0

        sharpe = 0.0
        if len(self._trades) >= 2:
            rets = np.array([t.net_pnl / start_cap for t in self._trades], dtype=np.float64)
            std = float(np.std(rets, ddof=1))
            if std > 0:
                sharpe = round(float(np.mean(rets) / std) * math.sqrt(252), 2)

        return BacktestReport(
            starting_capital=start_cap,
            ending_capital=round(start_cap + net, 2),
            total_trades=len(self._trades),
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate_pct=round(win_rate, 2),
            gross_pnl=gross,
            total_charges=charges,
            net_pnl=net,
            max_drawdown_inr=round(max_dd, 2),
            max_drawdown_pct=round(max_dd_pct, 2),
            sharpe_ratio=sharpe,
            profit_factor=round(profit_factor, 2),
            expectancy_inr=round(expectancy_inr, 2),
            expectancy_r=round(expectancy_r, 3),
            avg_win_inr=round(avg_win, 2),
            avg_loss_inr=round(avg_loss, 2),
            payoff_ratio=round(payoff_ratio, 2),
            risk_rejected_count=risk_rejected_cnt,
            trades=self._trades,
            equity_curve=self._equity_curve,
        )
