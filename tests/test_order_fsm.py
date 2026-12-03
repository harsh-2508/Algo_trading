from __future__ import annotations

from datetime import datetime
import unittest

from backend.backtest.paper_broker import PaperBroker
from backend.core.clock import IST, MarketClock
from backend.core.config import ExecutionConfig, RiskConfig, ScheduleConfig
from backend.core.models import (
    Exchange,
    Instrument,
    OrderRequest,
    OrderStatus,
    OrderType,
    Position,
    ProductType,
    RegimeType,
    Side,
    Signal,
    SignalAction,
    Tick,
    Validity,
)
from backend.execution.order_manager import IllegalStateTransitionError, OrderManager
from backend.execution.trailing_stop import TrailingStopManager
from backend.risk.firewall import RiskFirewall
from backend.risk.rate_limiter import MPPCalculator, TokenBucketRateLimiter
from backend.storage.redis_store import RedisStore
from backend.storage.tsdb_writer import TSDBWriter


class TestOrderFSMAndTrailingStop(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clock = MarketClock(ScheduleConfig())
        dt = datetime(2026, 11, 20, 10, 30, 0, tzinfo=IST)
        self.now_ns = int(dt.timestamp() * 1_000_000_000)
        self.clock.set_simulated_ns(self.now_ns)

        self.redis = RedisStore()
        self.tsdb = TSDBWriter(dsn="postgresql://localhost/unused")
        self.broker = PaperBroker(self.clock, initial_cash=1_000_000.0)
        self.risk_cfg = RiskConfig(
            total_capital_inr=1_000_000.0,
            risk_per_trade_pct=1.0,
            max_position_notional_inr=800_000.0,
            max_portfolio_exposure_inr=1_000_000.0,
        )
        self.mpp = MPPCalculator(buffer_pct=0.20)
        self.risk = RiskFirewall(self.risk_cfg, self.clock, self.redis, self.mpp)
        self.limiter = TokenBucketRateLimiter(self.redis, max_ops=8.0)
        self.exec_cfg = ExecutionConfig(iceberg_slice_delay_ms=1)
        self.order_mgr = OrderManager(
            broker=self.broker,
            risk_firewall=self.risk,
            rate_limiter=self.limiter,
            redis_store=self.redis,
            tsdb_writer=self.tsdb,
            clock=self.clock,
            exec_config=self.exec_cfg,
        )

    async def test_iceberg_freeze_qty_slicing_and_no_mkt_orders(self) -> None:
        # NIFTY option freeze qty = 1800, lot = 75 -> 4500 qty slices into 1800, 1800, 900
        slices = self.order_mgr.slice_for_freeze_qty(
            total_qty=4500, freeze_qty=1800, lot_size=75
        )
        self.assertEqual(slices, [1800, 1800, 900])

        inst = Instrument(
            exchange=Exchange.NSE_FO,
            token="55555",
            symbol="NIFTY",
            trading_symbol="NIFTY26NOV24500CE",
            instrument_type="OPTIDX",
            lot_size=75,
            tick_size=0.05,
            freeze_qty=1800,
        )
        tick = Tick(
            token="55555",
            symbol="NIFTY26NOV24500CE",
            exchange=Exchange.NSE_FO,
            ltp=120.0,
            ltq=75,
            volume=50000,
            oi=100000,
            bid=119.95,
            ask=120.05,
            bid_qty=300,
            ask_qty=300,
            atp=120.0,
            exchange_ts_ns=self.now_ns,
            recv_ts_ns=self.now_ns,
        )
        await self.broker.ingest_tick(tick)

        sig = Signal(
            signal_id="sig_opt_1",
            strategy_id="orb_vwap_momentum",
            symbol="NIFTY26NOV24500CE",
            token="55555",
            exchange=Exchange.NSE_FO,
            action=SignalAction.ENTER_LONG,
            side=Side.BUY,
            reference_price=120.0,
            stop_loss=117.5,  # 10,000 / 2.5 = 4000 -> floored to 75 lot -> 3975 qty -> 3 slices (1800, 1800, 375)
            target=130.0,
            atr=2.0,
            regime=RegimeType.TRENDING_UP,
            confidence=0.9,
            reason="OPT_ICEBERG_TEST",
            ts_ns=self.now_ns,
        )
        orders = await self.order_mgr.execute_signal(sig, inst, tick, {})
        self.assertEqual([o.request.quantity for o in orders], [1800, 1800, 375])
        for o in orders:
            self.assertEqual(o.request.order_type, OrderType.LIMIT)  # Never MKT
            self.assertEqual(o.status, OrderStatus.FILLED)
            self.assertIsNotNone(o.request.parent_order_id)

    async def test_illegal_fsm_transition_raises(self) -> None:
        inst = Instrument(
            exchange=Exchange.NSE_CM,
            token="1001",
            symbol="SBIN",
            trading_symbol="SBIN-EQ",
        )
        tick = Tick(
            token="1001",
            symbol="SBIN-EQ",
            exchange=Exchange.NSE_CM,
            ltp=800.0,
            ltq=10,
            volume=10000,
            oi=0,
            bid=799.9,
            ask=800.1,
            bid_qty=100,
            ask_qty=100,
            atp=800.0,
            exchange_ts_ns=self.now_ns,
            recv_ts_ns=self.now_ns,
        )
        sig = Signal(
            signal_id="sig_sbin",
            strategy_id="orb_vwap_momentum",
            symbol="SBIN-EQ",
            token="1001",
            exchange=Exchange.NSE_CM,
            action=SignalAction.ENTER_LONG,
            side=Side.BUY,
            reference_price=800.0,
            stop_loss=790.0,
            target=825.0,
            atr=5.0,
            regime=RegimeType.TRENDING_UP,
            confidence=0.8,
            reason="FSM_TEST",
            ts_ns=self.now_ns,
        )
        orders = await self.order_mgr.execute_signal(sig, inst, tick, {})
        filled_order = orders[0]
        self.assertEqual(filled_order.status, OrderStatus.FILLED)
        with self.assertRaises(IllegalStateTransitionError):
            await self.order_mgr.transition(filled_order, OrderStatus.OPEN)

    async def test_paper_broker_rejects_naked_mkt(self) -> None:
        req = OrderRequest(
            client_order_id="coid_bad",
            strategy_id="test",
            symbol="SBIN-EQ",
            token="1001",
            exchange=Exchange.NSE_CM,
            side=Side.BUY,
            product=ProductType.MIS,
            order_type=OrderType.MARKET,
            validity=Validity.DAY,
            quantity=10,
            price=0.0,
        )
        with self.assertRaises(ValueError):
            await self.broker.place_order(req)

    async def test_trailing_stop_1r_breakeven_and_hit(self) -> None:
        tsm = TrailingStopManager(
            order_manager=self.order_mgr,
            clock=self.clock,
            exec_config=ExecutionConfig(breakeven_trigger_r=1.0, trailing_atr_multiplier=1.5),
            mpp_calc=self.mpp,
        )
        inst = Instrument(
            exchange=Exchange.NSE_CM,
            token="1001",
            symbol="INFY",
            trading_symbol="INFY-EQ",
        )
        pos = Position(
            symbol="INFY-EQ",
            token="1001",
            exchange=Exchange.NSE_CM,
            product=ProductType.MIS,
            side=Side.BUY,
            quantity=50,
            avg_entry_price=1500.0,
            ltp=1500.0,
            strategy_id="orb_vwap_momentum",
            stop_loss=1485.0,
            target=1550.0,
            initial_risk_r=15.0,
            atr=6.0,
        )
        positions = {"INFY-EQ": pos}

        # Price moves +1R (1515.0) -> breakeven armed & trailing moves SL up
        t1 = Tick(
            token="1001",
            symbol="INFY-EQ",
            exchange=Exchange.NSE_CM,
            ltp=1516.0,
            ltq=10,
            volume=1000,
            oi=0,
            bid=1515.9,
            ask=1516.1,
            bid_qty=100,
            ask_qty=100,
            atp=1516.0,
            exchange_ts_ns=self.now_ns,
            recv_ts_ns=self.now_ns,
        )
        res = await tsm.on_tick(t1, pos, inst, positions)
        self.assertIsNone(res)
        self.assertTrue(pos.breakeven_armed)
        self.assertGreaterEqual(pos.stop_loss, 1500.75)

        # Price drops to trailed SL -> triggers exit order
        t2 = Tick(
            token="1001",
            symbol="INFY-EQ",
            exchange=Exchange.NSE_CM,
            ltp=pos.stop_loss - 0.10,
            ltq=10,
            volume=1100,
            oi=0,
            bid=pos.stop_loss - 0.15,
            ask=pos.stop_loss - 0.05,
            bid_qty=100,
            ask_qty=100,
            atp=pos.stop_loss,
            exchange_ts_ns=self.now_ns + 1_000_000_000,
            recv_ts_ns=self.now_ns + 1_000_000_000,
        )
        await self.broker.ingest_tick(t2)
        res2 = await tsm.on_tick(t2, pos, inst, positions)
        self.assertEqual(res2, "STOP_LOSS_HIT")
        self.assertTrue(any(o.request.side == Side.SELL for o in self.order_mgr.all_orders()))

    async def test_idempotent_order_deduplication(self) -> None:
        inst = Instrument(
            exchange=Exchange.NSE_CM,
            token="1001",
            symbol="SBIN",
            trading_symbol="SBIN-EQ",
        )
        tick = Tick(
            token="1001",
            symbol="SBIN-EQ",
            exchange=Exchange.NSE_CM,
            ltp=800.0,
            ltq=10,
            volume=10000,
            oi=0,
            bid=799.9,
            ask=800.1,
            bid_qty=100,
            ask_qty=100,
            atp=800.0,
            exchange_ts_ns=self.now_ns,
            recv_ts_ns=self.now_ns,
        )
        sig = Signal(
            signal_id="sig_dup_1",
            strategy_id="vwap_pullback",
            symbol="SBIN-EQ",
            token="1001",
            exchange=Exchange.NSE_CM,
            action=SignalAction.ENTER_LONG,
            side=Side.BUY,
            reference_price=800.0,
            stop_loss=790.0,
            target=820.0,
            atr=5.0,
            regime=RegimeType.TRENDING_UP,
            confidence=0.85,
            reason="DUP_TEST",
            ts_ns=self.now_ns,
        )
        first = await self.order_mgr.execute_signal(sig, inst, tick, {})
        second = await self.order_mgr.execute_signal(sig, inst, tick, {})
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].client_order_id, second[0].client_order_id)
        self.assertEqual(len(self.broker._orders), 1)

    async def test_protective_broker_sl_placed_modified_and_triggered(self) -> None:
        tsm = TrailingStopManager(
            order_manager=self.order_mgr,
            clock=self.clock,
            exec_config=ExecutionConfig(
                breakeven_trigger_r=1.0,
                trailing_atr_multiplier=1.5,
                place_broker_sl_order=True,
                sl_limit_slippage_pct=0.25,
            ),
            mpp_calc=self.mpp,
        )
        inst = Instrument(
            exchange=Exchange.NSE_CM,
            token="1001",
            symbol="INFY",
            trading_symbol="INFY-EQ",
        )
        await self.broker.subscribe_ticks([inst])
        pos = Position(
            symbol="INFY-EQ",
            token="1001",
            exchange=Exchange.NSE_CM,
            product=ProductType.MIS,
            side=Side.BUY,
            quantity=10,
            avg_entry_price=1500.0,
            ltp=1500.0,
            strategy_id="vwap_pullback",
            stop_loss=1485.0,
            target=1550.0,
            initial_risk_r=15.0,
            atr=6.0,
            opened_ts_ns=self.now_ns,
        )
        positions = {"INFY-EQ": pos}
        await tsm.arm_protective_stop(pos, inst)
        self.assertIsNotNone(pos.sl_order_id)
        sl_order = self.order_mgr.get_order(pos.sl_order_id or "")
        self.assertIsNotNone(sl_order)
        assert sl_order is not None
        self.assertEqual(sl_order.request.order_type, OrderType.SL)
        self.assertEqual(sl_order.request.trigger_price, 1485.0)
        self.assertEqual(sl_order.status, OrderStatus.OPEN)

        # Move +1R -> resting broker SL order trigger modifies upward
        t1 = Tick(
            token="1001",
            symbol="INFY",
            exchange=Exchange.NSE_CM,
            ltp=1516.0,
            ltq=10,
            volume=1200,
            oi=0,
            bid=1515.9,
            ask=1516.1,
            bid_qty=100,
            ask_qty=100,
            atp=1516.0,
            exchange_ts_ns=self.now_ns + 1_000_000_000,
            recv_ts_ns=self.now_ns + 1_000_000_000,
        )
        await tsm.on_tick(t1, pos, inst, positions)
        self.assertGreaterEqual(sl_order.request.trigger_price, 1500.75)

        # Drop tick onto trailed SL trigger -> resting broker SL fills directly in PaperBroker
        filled_cb_triggered: list[str] = []

        async def _on_rest(rec: dict) -> None:
            filled_cb_triggered.append(str(rec["nOrdNo"]))

        self.broker.set_order_fill_callback(_on_rest)
        t2 = Tick(
            token="1001",
            symbol="INFY",
            exchange=Exchange.NSE_CM,
            ltp=sl_order.request.trigger_price - 0.50,
            ltq=10,
            volume=1300,
            oi=0,
            bid=sl_order.request.trigger_price - 0.55,
            ask=sl_order.request.trigger_price - 0.45,
            bid_qty=100,
            ask_qty=100,
            atp=sl_order.request.trigger_price,
            exchange_ts_ns=self.now_ns + 2_000_000_000,
            recv_ts_ns=self.now_ns + 2_000_000_000,
        )
        await self.broker.ingest_tick(t2)
        self.assertEqual(filled_cb_triggered, [sl_order.broker_order_id])


if __name__ == "__main__":
    unittest.main()
