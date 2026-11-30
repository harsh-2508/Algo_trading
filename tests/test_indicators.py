from __future__ import annotations

from datetime import datetime
import unittest

import numpy as np

from backend.core.clock import IST
from backend.core.models import Exchange, Tick
from backend.engine.indicators import (
    adx_di,
    atr_step,
    atr_wilder,
    compute_orb_levels,
    ema_series,
    ema_step,
    rsi_wilder,
    supertrend,
    vwap_series_with_bands,
    vwap_step,
)
from backend.engine.ring_buffer import MultiTimeframeBarManager, OHLCVRingBuffer


class TestIndicatorsAndRingBuffer(unittest.TestCase):
    def test_ema_series_and_step_match(self) -> None:
        vals = np.array([100.0, 102.0, 101.0, 104.0, 106.0, 108.0], dtype=np.float64)
        series = ema_series(vals, period=3)
        self.assertTrue(np.isnan(series[0]))
        self.assertTrue(np.isnan(series[1]))
        self.assertAlmostEqual(series[2], (100.0 + 102.0 + 101.0) / 3.0, places=6)

        step_val = series[2]
        for i in range(3, len(vals)):
            step_val = ema_step(step_val, vals[i], 3)
            self.assertAlmostEqual(step_val, series[i], places=8)

    def test_vwap_series_and_step(self) -> None:
        high = np.array([102.0, 105.0, 106.0], dtype=np.float64)
        low = np.array([98.0, 101.0, 102.0], dtype=np.float64)
        close = np.array([100.0, 104.0, 105.0], dtype=np.float64)
        vol = np.array([1000.0, 2000.0, 1500.0], dtype=np.float64)

        vwap, u1, l1, u2, l2, z = vwap_series_with_bands(high, low, close, vol)
        self.assertTrue(np.all(u2 >= u1))
        self.assertTrue(np.all(u1 >= vwap))
        self.assertTrue(np.all(vwap >= l1))
        self.assertTrue(np.all(l1 >= l2))

        cum_pv = cum_vol = cum_pv2 = 0.0
        for i in range(len(close)):
            tp = (high[i] + low[i] + close[i]) / 3.0
            cum_pv, cum_vol, cum_pv2, cur_v, _ = vwap_step(
                cum_pv, cum_vol, cum_pv2, tp, vol[i]
            )
            self.assertAlmostEqual(cur_v, vwap[i], places=8)

    def test_atr_rsi_supertrend_adx(self) -> None:
        n = 50
        base = np.linspace(1000.0, 1080.0, n)
        high = base + 4.0
        low = base - 3.0
        close = base + 1.0

        atr = atr_wilder(high, low, close, period=14)
        self.assertFalse(np.isnan(atr[-1]))
        self.assertGreater(atr[-1], 0.0)

        next_atr = atr_step(atr[-2], close[-2], high[-1], low[-1], 14)
        self.assertAlmostEqual(next_atr, atr[-1], places=8)

        rsi = rsi_wilder(close, period=14)
        self.assertGreater(rsi[-1], 70.0)  # strong uptrend

        st_dir, st_line, _, _ = supertrend(high, low, close, period=10, multiplier=3.0)
        self.assertEqual(int(st_dir[-1]), 1)
        self.assertLess(st_line[-1], close[-1])

        adx, pdi, mdi = adx_di(high, low, close, period=14)
        self.assertFalse(np.isnan(adx[-1]))
        self.assertGreater(pdi[-1], mdi[-1])

    def test_compute_orb_levels(self) -> None:
        day_start = datetime(2026, 11, 20, 9, 15, 0, tzinfo=IST)
        base_ns = int(day_start.timestamp() * 1_000_000_000)
        ts = np.array([base_ns + i * 300 * 1_000_000_000 for i in range(6)], dtype=np.int64)
        high = np.array([105.0, 108.0, 107.0, 112.0, 115.0, 116.0], dtype=np.float64)
        low = np.array([99.0, 100.0, 101.0, 106.0, 108.0, 110.0], dtype=np.float64)

        orb_end = base_ns + 15 * 60 * 1_000_000_000
        oh, ol, rng, done = compute_orb_levels(ts, high, low, base_ns, orb_end)
        self.assertTrue(done)
        self.assertAlmostEqual(oh, 108.0)
        self.assertAlmostEqual(ol, 99.0)
        self.assertAlmostEqual(rng, 9.0)

    def test_ring_buffer_wraparound_and_mtf_aggregation(self) -> None:
        buf = OHLCVRingBuffer(capacity=3)
        mgr = MultiTimeframeBarManager(capacity=16, timeframes=(60, 300))

        t0 = int(datetime(2026, 11, 20, 9, 15, 0, tzinfo=IST).timestamp() * 1_000_000_000)
        closed_1m = 0
        for sec in range(0, 200, 20):
            ts = t0 + sec * 1_000_000_000
            tick = Tick(
                token="1001",
                symbol="RELIANCE",
                exchange=Exchange.NSE_CM,
                ltp=2900.0 + sec * 0.1,
                ltq=10,
                volume=1000 + sec * 5,
                oi=0,
                bid=2900.0,
                ask=2900.1,
                bid_qty=100,
                ask_qty=100,
                atp=2900.0,
                exchange_ts_ns=ts,
                recv_ts_ns=ts,
            )
            bars = mgr.on_tick(tick)
            for b in bars:
                if b.timeframe_sec == 60:
                    closed_1m += 1
                    buf.append_bar(b)

        self.assertGreaterEqual(closed_1m, 3)
        self.assertEqual(len(buf), 3)
        arr = buf.to_arrays()
        # Timestamps in wrapped ring buffer must remain strictly increasing
        self.assertTrue(np.all(np.diff(arr["timestamps_ns"]) > 0))


if __name__ == "__main__":
    unittest.main()
