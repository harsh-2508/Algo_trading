from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import uuid

from backend.core.clock import MarketClock
from backend.core.config import ExecutionConfig
from backend.core.logger import get_logger
from backend.core.models import (
    Instrument,
    OrderStatus,
    Position,
    RegimeType,
    Side,
    Signal,
    SignalAction,
    Tick,
)
from backend.execution.order_manager import OrderManager
from backend.risk.rate_limiter import MPPCalculator

logger = get_logger(__name__)


class TrailingStopManager:
    """Manages 1R breakeven lock, ATR trailing stop, target exits, and 15:12 IST square-off."""

    def __init__(
        self,
        order_manager: OrderManager,
        clock: MarketClock,
        exec_config: ExecutionConfig | None = None,
        mpp_calc: MPPCalculator | None = None,
        alert_cb: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._order_mgr = order_manager
        self._clock = clock
        self._cfg = exec_config or ExecutionConfig()
        self._mpp = mpp_calc or MPPCalculator(default_tick_size=self._cfg.default_tick_size)
        self._alert_cb = alert_cb
        self._square_off_done_today = False
        self._exiting_symbols: set[str] = set()
        self._scheduler_task: asyncio.Task[None] | None = None
        self._running = False

    def reset_daily(self) -> None:
        self._square_off_done_today = False
        self._exiting_symbols.clear()

    async def arm_protective_stop(
        self,
        position: Position,
        instrument: Instrument,
    ) -> None:
        """Place resting broker-side SL order immediately on position open."""
        if not self._cfg.place_broker_sl_order or position.stop_loss <= 0:
            return
        await self._order_mgr.place_protective_sl_order(
            position=position,
            instrument=instrument,
            mpp_calc=self._mpp,
        )

    def start_square_off_scheduler(
        self,
        positions: dict[str, Position],
        instruments: dict[str, Instrument],
        latest_ticks: dict[str, Tick],
    ) -> None:
        if self._running:
            return
        self._running = True
        self._scheduler_task = asyncio.create_task(
            self._square_off_loop(positions, instruments, latest_ticks),
            name="sebi-1512-auto-square-off",
        )

    async def stop(self) -> None:
        self._running = False
        if self._scheduler_task is not None:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass

    async def _square_off_loop(
        self,
        positions: dict[str, Position],
        instruments: dict[str, Instrument],
        latest_ticks: dict[str, Tick],
    ) -> None:
        while self._running:
            await asyncio.sleep(1.0)
            if self._square_off_done_today:
                continue
            if self._clock.is_square_off_time():
                self._square_off_done_today = True
                await self.flatten_all_positions(
                    positions=positions,
                    instruments=instruments,
                    latest_ticks=latest_ticks,
                    reason="SEBI_1512_MANDATORY_AUTO_SQUARE_OFF",
                )

    async def on_tick(
        self,
        tick: Tick,
        position: Position | None,
        instrument: Instrument,
        open_positions: dict[str, Position],
    ) -> str | None:
        """Update position MTM, arm 1R breakeven, trail SL, and exit if breached."""
        if position is None or position.quantity <= 0:
            return None

        position.ltp = tick.ltp
        position.updated_ts_ns = tick.recv_ts_ns

        if position.symbol in self._exiting_symbols:
            return None

        is_long = position.side == Side.BUY
        tick_size = instrument.tick_size or self._cfg.default_tick_size

        # 1. Check Stop Loss or Target Breach
        if position.stop_loss > 0:
            if (is_long and tick.ltp <= position.stop_loss) or (
                not is_long and tick.ltp >= position.stop_loss
            ):
                await self._trigger_exit(
                    position=position,
                    instrument=instrument,
                    tick=tick,
                    open_positions=open_positions,
                    reason="TRAILING_STOP_HIT" if position.trailing_active else "STOP_LOSS_HIT",
                )
                return "STOP_LOSS_HIT"

        if position.target > 0:
            if (is_long and tick.ltp >= position.target) or (
                not is_long and tick.ltp <= position.target
            ):
                await self._trigger_exit(
                    position=position,
                    instrument=instrument,
                    tick=tick,
                    open_positions=open_positions,
                    reason="TARGET_HIT",
                )
                return "TARGET_HIT"

        # 2. 1R Breakeven Lock
        if position.initial_risk_r > 0 and not position.breakeven_armed:
            favorable = (
                (tick.ltp - position.avg_entry_price)
                if is_long
                else (position.avg_entry_price - tick.ltp)
            )
            if favorable >= self._cfg.breakeven_trigger_r * position.initial_risk_r:
                buf = position.avg_entry_price * (self._cfg.breakeven_buffer_pct / 100.0)
                be_sl = (
                    position.avg_entry_price + buf
                    if is_long
                    else position.avg_entry_price - buf
                )
                be_sl = self._mpp.round_to_tick(be_sl, tick_size=tick_size)
                if (is_long and be_sl > position.stop_loss) or (
                    not is_long and (position.stop_loss == 0 or be_sl < position.stop_loss)
                ):
                    position.stop_loss = be_sl
                    position.breakeven_armed = True
                    position.trailing_active = True
                    await self._order_mgr.modify_protective_sl_order(
                        position, instrument, self._mpp
                    )
                    logger.info(
                        "breakeven_1r_armed",
                        symbol=position.symbol,
                        new_sl=be_sl,
                        ltp=tick.ltp,
                    )

        # 3. Dynamic ATR Trailing Stop (once breakeven armed or price moves favorably)
        if position.breakeven_armed and position.atr > 0:
            trail_dist = self._cfg.trailing_atr_multiplier * position.atr
            if is_long:
                candidate = self._mpp.round_to_tick(
                    tick.ltp - trail_dist, tick_size=tick_size, mode="floor"
                )
                if candidate > position.stop_loss:
                    position.stop_loss = candidate
                    await self._order_mgr.modify_protective_sl_order(
                        position, instrument, self._mpp
                    )
            else:
                candidate = self._mpp.round_to_tick(
                    tick.ltp + trail_dist, tick_size=tick_size, mode="ceil"
                )
                if position.stop_loss == 0 or candidate < position.stop_loss:
                    position.stop_loss = candidate
                    await self._order_mgr.modify_protective_sl_order(
                        position, instrument, self._mpp
                    )

        return None

    async def _trigger_exit(
        self,
        position: Position,
        instrument: Instrument,
        tick: Tick,
        open_positions: dict[str, Position],
        reason: str,
    ) -> None:
        self._exiting_symbols.add(position.symbol)
        try:
            # Cancel resting broker-side SL first so exit never double-fills
            if position.sl_order_id:
                sl_order = self._order_mgr.get_order(position.sl_order_id)
                if sl_order is not None and sl_order.status == OrderStatus.FILLED:
                    return
                cancelled = await self._order_mgr.cancel_order(position.sl_order_id)
                if not cancelled:
                    sl_after = self._order_mgr.get_order(position.sl_order_id)
                    if sl_after is not None and sl_after.status == OrderStatus.FILLED:
                        return
                position.sl_order_id = None

            exit_side = position.side.opposite()
            action = (
                SignalAction.EXIT_LONG
                if position.side == Side.BUY
                else SignalAction.EXIT_SHORT
            )
            sig = Signal(
                signal_id=f"exit_{uuid.uuid4().hex[:10]}",
                strategy_id=position.strategy_id,
                symbol=position.symbol,
                token=position.token,
                exchange=position.exchange,
                action=action,
                side=exit_side,
                reference_price=tick.ltp,
                stop_loss=0.0,
                target=0.0,
                atr=position.atr,
                regime=RegimeType.CHOP_NO_TRADE,
                confidence=1.0,
                reason=reason,
                ts_ns=tick.recv_ts_ns,
                requested_qty=position.quantity,
            )
            await self._order_mgr.execute_signal(
                signal=sig,
                instrument=instrument,
                latest_tick=tick,
                open_positions=open_positions,
                product=position.product,
            )
        finally:
            self._exiting_symbols.discard(position.symbol)

    async def flatten_all_positions(
        self,
        positions: dict[str, Position],
        instruments: dict[str, Instrument],
        latest_ticks: dict[str, Tick],
        reason: str = "MANUAL_SQUARE_OFF",
    ) -> int:
        logger.warning("flatten_all_positions_triggered", reason=reason)
        cancelled = await self._order_mgr.cancel_all_open_orders()
        flattened = 0

        for sym, pos in list(positions.items()):
            if pos.quantity <= 0:
                continue
            inst = instruments.get(sym) or Instrument(
                exchange=pos.exchange,
                token=pos.token,
                symbol=sym,
                trading_symbol=sym,
            )
            tick = latest_ticks.get(sym) or Tick(
                token=pos.token,
                symbol=sym,
                exchange=pos.exchange,
                ltp=pos.ltp or pos.avg_entry_price,
                ltq=0,
                volume=0,
                oi=0,
                bid=pos.ltp or pos.avg_entry_price,
                ask=pos.ltp or pos.avg_entry_price,
                bid_qty=0,
                ask_qty=0,
                atp=pos.ltp or pos.avg_entry_price,
                exchange_ts_ns=self._clock.now_ns(),
                recv_ts_ns=self._clock.now_ns(),
            )
            await self._trigger_exit(pos, inst, tick, positions, reason)
            flattened += 1

        if self._alert_cb is not None:
            await self._alert_cb(
                f"🛑 SQUARE-OFF COMPLETE ({reason})\nCancelled orders: {cancelled}\nFlattened positions: {flattened}"
            )
        return flattened
