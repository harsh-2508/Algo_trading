from __future__ import annotations

import unittest

from backend.backtest.charges import ChargeRates, IndianChargesCalculator, SegmentType


class TestIndianStatutoryCharges(unittest.TestCase):
    def setUp(self) -> None:
        self.calc = IndianChargesCalculator()

    def test_equity_intraday_charges(self) -> None:
        # Buy 100 @ 1000 = 1,00,000; Sell 100 @ 1010 = 1,01,000
        cb = self.calc.calculate(
            segment=SegmentType.EQUITY_INTRADAY,
            quantity=100,
            buy_price=1000.0,
            sell_price=1010.0,
        )
        self.assertEqual(cb.buy_turnover, 100_000.0)
        self.assertEqual(cb.sell_turnover, 101_000.0)
        self.assertEqual(cb.brokerage, 40.0)  # min(20, 30) + min(20, 30.3)
        self.assertEqual(cb.stt, 25.0)        # round(101000 * 0.00025) = 25
        self.assertEqual(cb.stamp_duty, 3.0)  # round(100000 * 0.00003) = 3
        self.assertGreater(cb.gst, 7.0)
        self.assertGreater(cb.total_charges, 70.0)
        self.assertAlmostEqual(cb.breakeven_points, cb.total_charges / 100.0, places=4)

    def test_nse_options_charges(self) -> None:
        # 1 lot NIFTY (75 qty) Buy @ 100, Sell @ 120
        cb = self.calc.calculate(
            segment=SegmentType.EQUITY_OPTIONS,
            quantity=75,
            buy_price=100.0,
            sell_price=120.0,
        )
        self.assertEqual(cb.brokerage, 40.0)
        self.assertEqual(cb.stt, 9.0)  # round(9000 * 0.001)
        self.assertGreater(cb.exchange_txn, 5.0)
        self.assertGreater(cb.total_charges, 60.0)

    def test_nse_futures_charges(self) -> None:
        cb = self.calc.calculate(
            segment=SegmentType.EQUITY_FUTURES,
            quantity=75,
            buy_price=24000.0,
            sell_price=24100.0,
        )
        # sell_to = 1,807,500 * 0.0002 = 361.5 -> 362
        self.assertEqual(cb.stt, 362.0)
        self.assertEqual(cb.stamp_duty, 36.0)  # round(1,800,000 * 0.00002)
        self.assertEqual(cb.brokerage, 40.0)

    def test_flat_brokerage_mode_small_account(self) -> None:
        flat_calc = IndianChargesCalculator(ChargeRates(flat_brokerage_mode=True))
        cb = flat_calc.calculate(
            segment=SegmentType.EQUITY_INTRADAY,
            quantity=10,
            buy_price=1000.0,
            sell_price=1005.0,
        )
        self.assertEqual(cb.brokerage, 40.0)  # Flat Rs 20 buy + Rs 20 sell on Rs 10k position
        self.assertGreater(cb.total_charges, 48.0)  # ~0.5% drag on Rs 10,000 notional


if __name__ == "__main__":
    unittest.main()
