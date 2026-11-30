from __future__ import annotations

from datetime import datetime
import time
import unittest

from backend.core.clock import IST, MarketClock
from backend.core.config import RiskConfig, ScheduleConfig
from backend.core.models import (
    Exchange,
    Instrument,
    Position,
    ProductType,
    RegimeType,
    Side,
    Signal,
    SignalAction,
    Tick,
)
from backend.risk.firewall import RiskFirewall
from backend.risk.rate_limiter import MPPCalculator, TokenBucketRateLimiter
from backend.storage.redis_store import RedisStore


class TestRiskFirewallAndCompliance(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clock = MarketClock(ScheduleConfig())
        # Set clock to 2026-11-20 10:15:00 IST (a normal trading Friday)
        dt = datetime(2026, 11, 20, 10, 15, 0, tzinfo=IST)
        self.now_ns = int(dt.timestamp() * 1_000_000_000)
        self.clock.set_simulated_ns(self.now_ns)

        self.redis = RedisStore()
        self.cfg = RiskConfig(
            total_capital_inr=500_000.0,
            risk_per_trade_pct=1.0,  # Rs 5,000 risk budget
            max_daily_drawdown_pct=2.0,
            max_daily_loss_inr=10_000.0,
            max_open_positions=2,
            max_position_notional_inr=250_000.0,
            max_portfolio_exposure_inr=400_000.0,
            max_orders_per_second=8.0,
            mpp_buffer_pct=0.20,
        )
        self.mpp = MPPCalculator(buffer_pct=0.20, default_tick_size=0.05)
        self.firewall = RiskFirewall(self.cfg, self.clock, self.redis, self.mpp)
        self.inst = Instrument(
            exchange=Exchange.NSE_CM,
            token="2885",
            symbol="RELIANCE",
            trading_symbol="RELIANCE-EQ",
            lot_size=1,
            tick_size=0.05,
            freeze_qty=100000,
        )

    def _make_tick(self, ltp: float = 1000.0, age_ms: int = 10) -> Tick:
        ts = self.now_ns - age_ms * 1_000_000
        return Tick(
            token="2885",
            symbol="RELIANCE-EQ",
            exchange=Exchange.NSE_CM,
            ltp=ltp,
            ltq=10,
            volume=50000,
            oi=0,
            bid=ltp - 0.1,
            ask=ltp + 0.1,
            bid_qty=100,
            ask_qty=100,
            atp=ltp,
            exchange_ts_ns=ts,
            recv_ts_ns=ts,
        )

    def _make_signal(
        self,
        action: SignalAction = SignalAction.ENTER_LONG,
        side: Side = Side.BUY,
        ref: float = 1000.0,
        sl: float = 980.0,
    ) -> Signal:
        return Signal(
            signal_id="sig_1",
            strategy_id="orb_vwap_momentum",
            symbol="RELIANCE-EQ",
            token="2885",
            exchange=Exchange.NSE_CM,
            action=action,
            side=side,
            reference_price=ref,
            stop_loss=sl,
            target=1040.0,
            atr=10.0,
            regime=RegimeType.TRENDING_UP,
            confidence=0.85,
            reason="TEST",
            ts_ns=self.now_ns,
        )

    def test_mpp_tick_alignment(self) -> None:
        buy_lim = self.mpp.compute_marketable_limit(1000.0, Side.BUY, tick_size=0.05)
        sell_lim = self.mpp.compute_marketable_limit(1000.0, Side.SELL, tick_size=0.05)
        self.assertEqual(buy_lim, 1002.0)
        self.assertEqual(sell_lim, 998.0)

        # Ensure awkward decimal aligns cleanly to 0.05 tick
        odd_buy = self.mpp.compute_marketable_limit(1234.56, Side.BUY, tick_size=0.05)
        self.assertAlmostEqual(round(odd_buy * 20) / 20, odd_buy, places=6)
        self.assertGreater(odd_buy, 1234.56)

    async def test_atr_sizing_and_approval(self) -> None:
        tick = self._make_tick(1000.0)
        sig = self._make_signal(ref=1000.0, sl=980.0)  # stop_dist = 20 -> 5000/20 = 250 qty
        decision = await self.firewall.evaluate(sig, self.inst, tick, {})
        self.assertTrue(decision.approved)
        self.assertEqual(decision.approved_qty, 250)  # 250 * 1000 = 250k max notional
        self.assertEqual(decision.limit_price, 1002.0)

    async def test_rejects_stale_tick(self) -> None:
        stale_tick = self._make_tick(1000.0, age_ms=9000)
        sig = self._make_signal()
        decision = await self.firewall.evaluate(
            sig, self.inst, stale_tick, {}, stale_tick_threshold_ms=5000
        )
        self.assertFalse(decision.approved)
        self.assertIn("STALE_TICK", decision.reason)

    async def test_rejects_after_entry_cutoff_1505_ist(self) -> None:
        cutoff_dt = datetime(2026, 11, 20, 15, 7, 0, tzinfo=IST)
        self.clock.set_simulated_ns(int(cutoff_dt.timestamp() * 1_000_000_000))
        self.now_ns = self.clock.now_ns()
        tick = self._make_tick(1000.0)
        sig = self._make_signal()
        decision = await self.firewall.evaluate(sig, self.inst, tick, {})
        self.assertFalse(decision.approved)
        self.assertIn("MARKET_PHASE_BLOCKED", decision.reason)

    async def test_daily_loss_circuit_breaker_triggers_kill_switch(self) -> None:
        self.firewall.update_realized_pnl(-10_500.0)
        tick = self._make_tick(1000.0)
        sig = self._make_signal()
        decision = await self.firewall.evaluate(sig, self.inst, tick, {})
        self.assertFalse(decision.approved)
        self.assertIn("DAILY_LOSS_CIRCUIT_BREAKER", decision.reason)
        ks_active, _ = await self.redis.is_kill_switch_active()
        self.assertTrue(ks_active)

    async def test_duplicate_position_blocked_but_exit_allowed(self) -> None:
        open_pos = {
            "RELIANCE-EQ": Position(
                symbol="RELIANCE-EQ",
                token="2885",
                exchange=Exchange.NSE_CM,
                product=ProductType.MIS,
                side=Side.BUY,
                quantity=100,
                avg_entry_price=995.0,
                ltp=1000.0,
                strategy_id="orb_vwap_momentum",
            )
        }
        tick = self._make_tick(1000.0)
        entry_sig = self._make_signal()
        dec_entry = await self.firewall.evaluate(entry_sig, self.inst, tick, open_pos)
        self.assertFalse(dec_entry.approved)
        self.assertEqual(dec_entry.reason, "DUPLICATE_POSITION_BLOCKED")

        exit_sig = self._make_signal(
            action=SignalAction.EXIT_LONG, side=Side.SELL, ref=1000.0, sl=0.0
        )
        dec_exit = await self.firewall.evaluate(exit_sig, self.inst, tick, open_pos)
        self.assertTrue(dec_exit.approved)
        self.assertEqual(dec_exit.approved_qty, 100)

    async def test_token_bucket_8_ops_cap(self) -> None:
        limiter = TokenBucketRateLimiter(self.redis, max_ops=8.0)
        allowed_count = 0
        for _ in range(12):
            ok, _ = await limiter.try_acquire(1.0)
            if ok:
                allowed_count += 1
        # Initial burst capacity is strictly 8.0 tokens
        self.assertEqual(allowed_count, 8)
        t0 = time.monotonic()
        ok_next = await limiter.acquire(1.0, timeout_sec=1.0)
        self.assertTrue(ok_next)
        self.assertGreaterEqual(time.monotonic() - t0, 0.08)


if __name__ == "__main__":
    unittest.main()
