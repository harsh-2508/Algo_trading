from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SegmentType(StrEnum):
    EQUITY_INTRADAY = "EQUITY_INTRADAY"
    EQUITY_DELIVERY = "EQUITY_DELIVERY"
    EQUITY_FUTURES = "EQUITY_FUTURES"
    EQUITY_OPTIONS = "EQUITY_OPTIONS"


@dataclass(frozen=True, slots=True)
class ChargeRates:
    """Statutory Indian Exchange & Tax Rates (NSE + SEBI + Stamp Act)."""

    brokerage_per_order: float = 20.0
    equity_intraday_brokerage_pct: float = 0.0003  # 0.03% capped at brokerage_per_order
    flat_brokerage_mode: bool = False  # True => flat Rs 20/order even on small orders

    stt_equity_intraday_sell: float = 0.00025  # 0.025%
    stt_equity_delivery_both: float = 0.00100  # 0.10%
    stt_futures_sell: float = 0.00020          # 0.02%
    stt_options_sell: float = 0.00100          # 0.10%

    exch_nse_cm: float = 0.0000297             # 0.00297%
    exch_nse_fut: float = 0.0000173            # 0.00173%
    exch_nse_opt: float = 0.0003503            # 0.03503%

    sebi_fee: float = 0.000001                 # Rs 10 / crore
    ipft_cm_fut: float = 0.000001              # Rs 10 / crore
    ipft_opt: float = 0.000005                 # Rs 50 / crore

    stamp_equity_intraday_buy: float = 0.00003 # 0.003%
    stamp_equity_delivery_buy: float = 0.00015 # 0.015%
    stamp_futures_buy: float = 0.00002         # 0.002%
    stamp_options_buy: float = 0.00003         # 0.003%

    gst_rate: float = 0.18                     # 18%


@dataclass(frozen=True, slots=True)
class ChargeBreakdown:
    segment: SegmentType
    quantity: int
    buy_price: float
    sell_price: float
    buy_turnover: float
    sell_turnover: float
    total_turnover: float
    brokerage: float
    stt: float
    exchange_txn: float
    sebi_fee: float
    ipft: float
    stamp_duty: float
    gst: float
    total_charges: float
    breakeven_points: float

    def to_dict(self) -> dict[str, float | str | int]:
        return {
            "segment": self.segment.value,
            "quantity": self.quantity,
            "buy_price": self.buy_price,
            "sell_price": self.sell_price,
            "buy_turnover": self.buy_turnover,
            "sell_turnover": self.sell_turnover,
            "total_turnover": self.total_turnover,
            "brokerage": self.brokerage,
            "stt": self.stt,
            "exchange_txn": self.exchange_txn,
            "sebi_fee": self.sebi_fee,
            "ipft": self.ipft,
            "stamp_duty": self.stamp_duty,
            "gst": self.gst,
            "total_charges": self.total_charges,
            "breakeven_points": self.breakeven_points,
        }


class IndianChargesCalculator:
    """Computes exact Indian round-trip statutory & brokerage charges."""

    def __init__(self, rates: ChargeRates | None = None) -> None:
        self.rates = rates or ChargeRates()

    def calculate(
        self,
        segment: SegmentType,
        quantity: int,
        buy_price: float,
        sell_price: float,
        buy_orders: int = 1,
        sell_orders: int = 1,
    ) -> ChargeBreakdown:
        if quantity <= 0 or buy_price < 0 or sell_price < 0:
            raise ValueError("Invalid quantity or prices for charge calculation")

        buy_to = buy_price * quantity
        sell_to = sell_price * quantity
        total_to = buy_to + sell_to
        r = self.rates

        # 1. Brokerage
        if segment in {SegmentType.EQUITY_INTRADAY, SegmentType.EQUITY_DELIVERY}:
            if segment == SegmentType.EQUITY_INTRADAY and r.flat_brokerage_mode:
                b_buy = (buy_orders * r.brokerage_per_order) if buy_to > 0 else 0.0
                b_sell = (sell_orders * r.brokerage_per_order) if sell_to > 0 else 0.0
            else:
                b_buy = (
                    min(r.brokerage_per_order, buy_to * r.equity_intraday_brokerage_pct)
                    if buy_to > 0
                    else 0.0
                )
                b_sell = (
                    min(r.brokerage_per_order, sell_to * r.equity_intraday_brokerage_pct)
                    if sell_to > 0
                    else 0.0
                )
            if segment == SegmentType.EQUITY_DELIVERY and r.brokerage_per_order == 20.0:
                # Standard discount delivery is 0; if brokerage_per_order overridden, keep consistent
                b_buy = 0.0
                b_sell = 0.0
            brokerage = b_buy + b_sell
        else:
            brokerage = (buy_orders + sell_orders) * r.brokerage_per_order

        # 2. STT (Rounded to nearest rupee per Indian STT rules)
        if segment == SegmentType.EQUITY_INTRADAY:
            stt = float(round(sell_to * r.stt_equity_intraday_sell))
        elif segment == SegmentType.EQUITY_DELIVERY:
            stt = float(round(total_to * r.stt_equity_delivery_both))
        elif segment == SegmentType.EQUITY_FUTURES:
            stt = float(round(sell_to * r.stt_futures_sell))
        else:
            stt = float(round(sell_to * r.stt_options_sell))

        # 3. Exchange Transaction Charge & IPFT
        if segment in {SegmentType.EQUITY_INTRADAY, SegmentType.EQUITY_DELIVERY}:
            exchange_txn = total_to * r.exch_nse_cm
            ipft = total_to * r.ipft_cm_fut
        elif segment == SegmentType.EQUITY_FUTURES:
            exchange_txn = total_to * r.exch_nse_fut
            ipft = total_to * r.ipft_cm_fut
        else:
            exchange_txn = total_to * r.exch_nse_opt
            ipft = total_to * r.ipft_opt

        # 4. SEBI Turnover Fee
        sebi_fee = total_to * r.sebi_fee

        # 5. Stamp Duty (Buy side only, rounded to nearest rupee)
        if segment == SegmentType.EQUITY_INTRADAY:
            stamp_duty = float(round(buy_to * r.stamp_equity_intraday_buy))
        elif segment == SegmentType.EQUITY_DELIVERY:
            stamp_duty = float(round(buy_to * r.stamp_equity_delivery_buy))
        elif segment == SegmentType.EQUITY_FUTURES:
            stamp_duty = float(round(buy_to * r.stamp_futures_buy))
        else:
            stamp_duty = float(round(buy_to * r.stamp_options_buy))

        # 6. GST (18% on Brokerage + Exchange Txn + SEBI + IPFT)
        gst = (brokerage + exchange_txn + sebi_fee + ipft) * r.gst_rate

        total_charges = round(
            brokerage + stt + exchange_txn + sebi_fee + ipft + stamp_duty + gst, 2
        )
        breakeven_points = round(total_charges / quantity, 4)

        return ChargeBreakdown(
            segment=segment,
            quantity=quantity,
            buy_price=buy_price,
            sell_price=sell_price,
            buy_turnover=round(buy_to, 2),
            sell_turnover=round(sell_to, 2),
            total_turnover=round(total_to, 2),
            brokerage=round(brokerage, 2),
            stt=round(stt, 2),
            exchange_txn=round(exchange_txn, 2),
            sebi_fee=round(sebi_fee, 4),
            ipft=round(ipft, 4),
            stamp_duty=round(stamp_duty, 2),
            gst=round(gst, 2),
            total_charges=total_charges,
            breakeven_points=breakeven_points,
        )
