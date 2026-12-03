from __future__ import annotations

from collections.abc import Awaitable, Callable

from backend.core.clock import MarketClock
from backend.core.config import RiskConfig
from backend.core.logger import get_logger
from backend.core.models import (
    Exchange,
    Instrument,
    Position,
    RiskDecision,
    Side,
    Signal,
    SignalAction,
    Tick,
)
from backend.risk.rate_limiter import MPPCalculator
from backend.storage.redis_store import RedisStore

logger = get_logger(__name__)


class RiskFirewall:
    """Non-bypassable pre-trade risk gate, notional budget ledger & ATR sizer."""

    def __init__(
        self,
        config: RiskConfig,
        clock: MarketClock,
        redis_store: RedisStore,
        mpp_calc: MPPCalculator | None = None,
    ) -> None:
        self.cfg = config
        self._clock = clock
        self._redis = redis_store
        self._mpp = mpp_calc or MPPCalculator(buffer_pct=config.mpp_buffer_pct)
        self._local_kill_switch = False
        self._local_kill_reason = ""
        self._realized_pnl_today = 0.0
        self._trades_today = 0
        self._consecutive_losses = 0
        self._cooldown_until_ns = 0
        self._flatten_cb: Callable[[str], Awaitable[int]] | None = None
        self._flattening = False

    def set_flatten_callback(self, cb: Callable[[str], Awaitable[int]] | None) -> None:
        self._flatten_cb = cb

    def reset_daily(self) -> None:
        self._realized_pnl_today = 0.0
        self._trades_today = 0
        self._consecutive_losses = 0
        self._cooldown_until_ns = 0

    def update_realized_pnl(self, realized_pnl: float) -> None:
        self._realized_pnl_today = realized_pnl

    def record_trade_result(self, net_pnl: float, ts_ns: int | None = None) -> None:
        """Record completed round-trip trade for trade-count & loss-streak throttling."""
        self._trades_today += 1
        now_ns = ts_ns if ts_ns is not None else self._clock.now_ns()
        if net_pnl > 0:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            if (
                self.cfg.max_consecutive_losses > 0
                and self._consecutive_losses >= self.cfg.max_consecutive_losses
                and self.cfg.consecutive_loss_cooldown_sec > 0
            ):
                self._cooldown_until_ns = (
                    now_ns + self.cfg.consecutive_loss_cooldown_sec * 1_000_000_000
                )
                logger.warning(
                    "loss_streak_cooldown_armed",
                    consecutive_losses=self._consecutive_losses,
                    cooldown_sec=self.cfg.consecutive_loss_cooldown_sec,
                )

    def effective_notional_cap(self) -> float:
        if self.cfg.enforce_notional_ledger:
            return min(self.cfg.max_deployed_notional_inr, self.cfg.max_portfolio_exposure_inr)
        return self.cfg.max_portfolio_exposure_inr

    def deployed_notional(self, open_positions: dict[str, Position]) -> float:
        return sum(p.notional_value for p in open_positions.values() if p.quantity > 0)

    def remaining_budget_inr(self, open_positions: dict[str, Position]) -> float:
        return max(0.0, self.effective_notional_cap() - self.deployed_notional(open_positions))

    async def trigger_kill_switch(self, reason: str, flatten: bool = True) -> None:
        self._local_kill_switch = True
        self._local_kill_reason = reason
        await self._redis.set_kill_switch(True, reason)
        logger.critical("kill_switch_activated", reason=reason)
        if flatten and self._flatten_cb is not None and not self._flattening:
            self._flattening = True
            try:
                await self._flatten_cb(f"KILL_SWITCH:{reason}")
            finally:
                self._flattening = False

    async def reset_kill_switch(self) -> None:
        self._local_kill_switch = False
        self._local_kill_reason = ""
        await self._redis.set_kill_switch(False, "")
        logger.warning("kill_switch_reset")

    def calculate_atr_position_size(
        self,
        entry_price: float,
        stop_loss: float,
        instrument: Instrument,
        current_portfolio_exposure: float,
    ) -> tuple[int, str]:
        if entry_price <= 0:
            return 0, "invalid_entry_price"

        stop_dist = abs(entry_price - stop_loss)
        if stop_dist <= 0:
            return 0, "zero_stop_distance"

        stop_pct = (stop_dist / entry_price) * 100.0
        if stop_pct < self.cfg.min_atr_stop_pct:
            stop_dist = entry_price * (self.cfg.min_atr_stop_pct / 100.0)
        elif stop_pct > self.cfg.max_atr_stop_pct:
            return 0, f"stop_too_wide:{stop_pct:.2f}%>{self.cfg.max_atr_stop_pct:.2f}%"

        risk_budget = (
            self.cfg.risk_per_trade_inr
            if self.cfg.risk_per_trade_inr > 0
            else self.cfg.total_capital_inr * (self.cfg.risk_per_trade_pct / 100.0)
        )
        raw_qty = int(risk_budget / stop_dist)

        # Size strictly from stop-loss and remaining cash/notional budget ledger
        max_pos_qty = int(self.cfg.max_position_notional_inr / entry_price)
        portfolio_cap = self.effective_notional_cap()
        rem_exposure = max(0.0, portfolio_cap - current_portfolio_exposure)
        max_port_qty = int(rem_exposure / entry_price)

        capped_qty = min(raw_qty, max_pos_qty, max_port_qty)
        lot = max(1, instrument.lot_size)
        lot_aligned_qty = (capped_qty // lot) * lot

        if lot_aligned_qty < lot:
            return 0, "insufficient_size_for_lot"
        return lot_aligned_qty, "ok"

    async def evaluate(
        self,
        signal: Signal,
        instrument: Instrument,
        latest_tick: Tick | None,
        open_positions: dict[str, Position],
        available_margin: float | None = None,
        stale_tick_threshold_ms: int = 5000,
    ) -> RiskDecision:
        is_exit = signal.action in {SignalAction.EXIT_LONG, SignalAction.EXIT_SHORT}

        # 1. Kill switch check (exits still allowed unless manual hard freeze? Exits reduce risk, allow exits on auto square-off, block entries!)
        redis_ks, redis_reason = await self._redis.is_kill_switch_active()
        if (self._local_kill_switch or redis_ks) and not is_exit:
            reason = self._local_kill_reason or redis_reason or "kill_switch_active"
            return RiskDecision(
                approved=False,
                reason=f"KILL_SWITCH:{reason}",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=signal.reference_price,
            )

        # 2. Clock & Market phase check
        now_ns = self._clock.now_ns()
        if not is_exit and not self._clock.can_open_new_positions(now_ns):
            return RiskDecision(
                approved=False,
                reason=f"MARKET_PHASE_BLOCKED:{self._clock.current_phase(now_ns).value}",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=signal.reference_price,
            )

        # 2.5 Options Buying Guard (SEBI retail protection)
        if (
            not is_exit
            and not self.cfg.allow_options_trading
            and (
                instrument.exchange in {Exchange.NSE_FO, Exchange.BSE_FO}
                and instrument.instrument_type.upper().startswith("OPT")
            )
        ):
            return RiskDecision(
                approved=False,
                reason="OPTIONS_TRADING_DISABLED",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=signal.reference_price,
            )

        # 2.6 Max Trades Per Day & Loss-Streak Cooldown
        if not is_exit and self.cfg.max_trades_per_day > 0 and self._trades_today >= self.cfg.max_trades_per_day:
            return RiskDecision(
                approved=False,
                reason=f"MAX_TRADES_PER_DAY_REACHED:{self._trades_today}",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=signal.reference_price,
            )
        if not is_exit and self._cooldown_until_ns > 0 and now_ns < self._cooldown_until_ns:
            rem_sec = int((self._cooldown_until_ns - now_ns) / 1_000_000_000)
            return RiskDecision(
                approved=False,
                reason=f"LOSS_STREAK_COOLDOWN:{rem_sec}s_remaining",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=signal.reference_price,
            )

        # 3. Stale tick & bid/ask spread sanity
        ref_ltp = signal.reference_price
        if latest_tick is not None:
            ref_ltp = latest_tick.ltp
            tick_age_ms = (now_ns - latest_tick.recv_ts_ns) / 1_000_000.0
            if not is_exit and tick_age_ms > stale_tick_threshold_ms:
                return RiskDecision(
                    approved=False,
                    reason=f"STALE_TICK:{tick_age_ms:.0f}ms>{stale_tick_threshold_ms}ms",
                    approved_qty=0,
                    limit_price=0.0,
                    mpp_ref_ltp=ref_ltp,
                )
            if (
                not is_exit
                and latest_tick.bid > 0
                and latest_tick.ask > 0
                and latest_tick.ask >= latest_tick.bid
                and ref_ltp > 0
            ):
                spread_bps = ((latest_tick.ask - latest_tick.bid) / ref_ltp) * 10_000.0
                if spread_bps > self.cfg.max_spread_bps:
                    return RiskDecision(
                        approved=False,
                        reason=f"WIDE_SPREAD:{spread_bps:.1f}bps>{self.cfg.max_spread_bps}bps",
                        approved_qty=0,
                        limit_price=0.0,
                        mpp_ref_ltp=ref_ltp,
                    )

        # 4. Daily Drawdown Circuit Breaker
        unrealized_total = sum(p.unrealized_pnl for p in open_positions.values())
        day_pnl = self._realized_pnl_today + unrealized_total
        max_loss_cap = min(
            self.cfg.max_daily_loss_inr,
            self.cfg.total_capital_inr * (self.cfg.max_daily_drawdown_pct / 100.0),
        )
        if not is_exit and day_pnl <= -abs(max_loss_cap):
            await self.trigger_kill_switch(
                f"DAILY_DRAWDOWN_BREACHED: {day_pnl:.2f} <= -{max_loss_cap:.2f}"
            )
            return RiskDecision(
                approved=False,
                reason=f"DAILY_LOSS_CIRCUIT_BREAKER:{day_pnl:.2f}",
                approved_qty=0,
                limit_price=0.0,
                mpp_ref_ltp=ref_ltp,
            )

        # 5. Compute MPP marketable limit price
        limit_price = self._mpp.compute_marketable_limit(
            ltp=ref_ltp,
            side=signal.side,
            tick_size=instrument.tick_size,
        )

        # Fat-finger deviation sanity check
        if ref_ltp > 0:
            dev_pct = abs(limit_price - ref_ltp) / ref_ltp * 100.0
            if dev_pct > self.cfg.fat_finger_deviation_pct:
                return RiskDecision(
                    approved=False,
                    reason=f"FAT_FINGER_DEVIATION:{dev_pct:.2f}%",
                    approved_qty=0,
                    limit_price=limit_price,
                    mpp_ref_ltp=ref_ltp,
                )

        # Price Band / Circuit Limit Check (DPR guard)
        if not is_exit and ref_ltp > 0:
            buf_frac = max(0.0, self.cfg.circuit_band_buffer_pct) / 100.0
            if instrument.lower_circuit > 0 and (
                ref_ltp <= instrument.lower_circuit * (1.0 + buf_frac)
                or limit_price < instrument.lower_circuit
            ):
                return RiskDecision(
                    approved=False,
                    reason=f"CIRCUIT_BAND_BLOCKED:near_or_below_lower({instrument.lower_circuit:.2f})",
                    approved_qty=0,
                    limit_price=limit_price,
                    mpp_ref_ltp=ref_ltp,
                )
            if instrument.upper_circuit > 0 and (
                ref_ltp >= instrument.upper_circuit * (1.0 - buf_frac)
                or limit_price > instrument.upper_circuit
            ):
                return RiskDecision(
                    approved=False,
                    reason=f"CIRCUIT_BAND_BLOCKED:near_or_above_upper({instrument.upper_circuit:.2f})",
                    approved_qty=0,
                    limit_price=limit_price,
                    mpp_ref_ltp=ref_ltp,
                )

        if is_exit:
            pos = open_positions.get(signal.symbol)
            exit_qty = signal.requested_qty or (pos.quantity if pos else 0)
            if exit_qty <= 0:
                return RiskDecision(
                    approved=False,
                    reason="NO_OPEN_POSITION_TO_EXIT",
                    approved_qty=0,
                    limit_price=limit_price,
                    mpp_ref_ltp=ref_ltp,
                )
            return RiskDecision(
                approved=True,
                reason="EXIT_APPROVED",
                approved_qty=exit_qty,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
                risk_snapshot={"day_pnl": day_pnl, "is_exit": True},
            )

        # 6. Entry Checks: Open position limits & duplicate symbol
        if signal.symbol in open_positions and open_positions[signal.symbol].quantity > 0:
            return RiskDecision(
                approved=False,
                reason="DUPLICATE_POSITION_BLOCKED",
                approved_qty=0,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
            )

        active_count = sum(1 for p in open_positions.values() if p.quantity > 0)
        if active_count >= self.cfg.max_open_positions:
            return RiskDecision(
                approved=False,
                reason=f"MAX_OPEN_POSITIONS_REACHED:{active_count}",
                approved_qty=0,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
            )

        current_exposure = self.deployed_notional(open_positions)
        sizing_price = max(ref_ltp, limit_price) if self.cfg.enforce_notional_ledger else ref_ltp
        qty, size_reason = self.calculate_atr_position_size(
            entry_price=sizing_price,
            stop_loss=signal.stop_loss,
            instrument=instrument,
            current_portfolio_exposure=current_exposure,
        )
        if qty <= 0:
            return RiskDecision(
                approved=False,
                reason=f"POSITION_SIZING_REJECTED:{size_reason}",
                approved_qty=0,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
            )

        if signal.requested_qty > 0:
            lot = max(1, instrument.lot_size)
            qty = max(lot, (min(qty, signal.requested_qty) // lot) * lot)

        est_notional = qty * limit_price
        portfolio_cap = self.effective_notional_cap()
        if self.cfg.enforce_notional_ledger and (current_exposure + est_notional) > portfolio_cap + 1e-6:
            return RiskDecision(
                approved=False,
                reason=f"NOTIONAL_BUDGET_EXCEEDED:deployed={current_exposure:.0f}+new={est_notional:.0f}>cap={portfolio_cap:.0f}",
                approved_qty=0,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
            )
        if (
            not self.cfg.enforce_notional_ledger
            and available_margin is not None
            and est_notional > available_margin * 4.5
        ):
            # Conservative MIS intraday margin check (max ~4.5x equity MIS leverage)
            return RiskDecision(
                approved=False,
                reason=f"INSUFFICIENT_MARGIN:notional={est_notional:.0f},avail={available_margin:.0f}",
                approved_qty=0,
                limit_price=limit_price,
                mpp_ref_ltp=ref_ltp,
            )

        snapshot = {
            "day_pnl": round(day_pnl, 2),
            "trades_today": self._trades_today,
            "consecutive_losses": self._consecutive_losses,
            "active_positions": active_count,
            "current_exposure": round(current_exposure, 2),
            "remaining_budget": round(max(0.0, portfolio_cap - current_exposure - est_notional), 2),
            "est_notional": round(est_notional, 2),
            "stop_loss": signal.stop_loss,
            "atr": round(signal.atr, 4),
            "regime": signal.regime.value,
        }
        return RiskDecision(
            approved=True,
            reason="APPROVED",
            approved_qty=qty,
            limit_price=limit_price,
            mpp_ref_ltp=ref_ltp,
            risk_snapshot=snapshot,
        )
