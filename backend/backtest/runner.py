from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import date, datetime, time, timedelta
import math
import time as py_time

import numpy as np

from backend.backtest.charges import SegmentType
from backend.backtest.engine import BacktestEngine, BacktestReport
from backend.core.clock import IST, MarketClock
from backend.core.config import load_settings
from backend.core.logger import configure_logging
from backend.core.models import Exchange, Instrument, Tick


_BASE_PRICES: dict[str, float] = {
    "RELIANCE": 2950.0,
    "HDFCBANK": 1720.0,
    "ICICIBANK": 1280.0,
    "INFY": 1860.0,
    "TCS": 4120.0,
    "SBIN": 825.0,
}

# Scenario archetypes cycled across trading days & symbols to exercise both
# ORB_VWAP_Momentum, VWAP_MeanReversion, regime chop filters, SL/trailing/targets,
# and 15:12 IST auto-square-off.
_DAY_REGIMES = [
    "BULL_ORB_TREND",
    "MEAN_REVERT_SWING",
    "BEAR_ORB_TREND",
    "CHOP_SQUEEZE",
    "BULL_ORB_LATE_FADE",
    "MEAN_REVERT_DOUBLE",
    "BEAR_ORB_GAP",
    "BULL_ORB_STRONG",
    "MEAN_REVERT_SWING",
    "TREND_HOLD_1512",
]


def _round_tick(price: float, tick_size: float = 0.05) -> float:
    return max(tick_size, round(round(price / tick_size) * tick_size, 2))


def _next_trading_days(clock: MarketClock, start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if clock.is_trading_day(cur):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def generate_historical_style_ticks(
    instruments: dict[str, Instrument],
    clock: MarketClock,
    num_days: int = 10,
    start_date: date = date(2026, 11, 16),
    step_sec: int = 30,
    seed: int = 42,
) -> tuple[list[Tick], list[date]]:
    """Generate realistic multi-day NSE intraday tick stream across 6 symbols."""
    rng = np.random.default_rng(seed)
    trading_days = _next_trading_days(clock, start_date, num_days)
    unique_insts = list({i.token: i for i in instruments.values()}.values())

    # Maintain day-to-day base price continuity
    spot_prices = {inst.symbol: _BASE_PRICES.get(inst.symbol, 1500.0) for inst in unique_insts}
    all_ticks: list[Tick] = []

    # Session from 09:15:00 IST to 15:20:00 IST (includes 15:12 auto square-off)
    session_seconds = (15 * 60 + 20 - (9 * 60 + 15)) * 60
    steps_per_day = session_seconds // step_sec

    for day_idx, day in enumerate(trading_days):
        day_open_dt = datetime.combine(day, time(9, 15, 0), tzinfo=IST)
        day_open_ns = int(day_open_dt.timestamp() * 1_000_000_000)

        # Precompute per-symbol intraday price & volume paths for this day
        sym_paths: dict[str, list[tuple[float, int, int]]] = {}
        for sym_idx, inst in enumerate(unique_insts):
            scenario = _DAY_REGIMES[(day_idx + sym_idx * 2) % len(_DAY_REGIMES)]
            base = spot_prices[inst.symbol]
            px = base * (1.0 + float(rng.normal(0.0, 0.0025)))
            cum_vol = 0
            path: list[tuple[float, int, int]] = []

            # Opening range is first 15 mins => 30 steps when step_sec=30
            orb_steps = (15 * 60) // step_sec
            mr_start_steps = (90 * 60) // step_sec  # After ~10:45 IST (30+ 3m bars built)

            for s in range(steps_per_day):
                ltq = int(rng.integers(55, 110))
                drift = 0.0
                noise_scale = 0.00028

                if scenario in {"BULL_ORB_TREND", "BULL_ORB_STRONG"}:
                    # 09:15-09:30 (s=0..29): establish ~0.55% ORB range, ending near upper mid
                    if s < 10:
                        drift = -0.00050
                    elif s < 22:
                        drift = 0.00060
                    elif s < orb_steps:
                        drift = -0.00035
                    elif s < orb_steps + 10:
                        # Tight coil right under ORB high (09:30-09:35)
                        drift = 0.00010
                    elif s < orb_steps + 20:
                        # Clean 5m breakout bar (09:35-09:40) with institutional volume surge
                        drift = 0.00060 if scenario != "BULL_ORB_STRONG" else 0.00075
                        ltq = int(rng.integers(180, 260))
                    elif s < orb_steps + 90:
                        # Follow-through trend hitting 1R breakeven + 2.5R target / ATR trail
                        drift = 0.00022 if scenario == "BULL_ORB_STRONG" else 0.00014
                    else:
                        drift = math.sin(s * 0.08) * 0.00018
                elif scenario == "TREND_HOLD_1512":
                    if s < 10:
                        drift = -0.00045
                    elif s < 22:
                        drift = 0.00055
                    elif s < orb_steps:
                        drift = -0.00030
                    elif s < int(steps_per_day * 0.82):
                        # Range-bound inside ORB through midday
                        drift = math.sin(s * 0.16) * 0.00015
                    elif s < int(steps_per_day * 0.86):
                        # Late breakout around 14:20-14:35 IST carried into 15:12 square-off
                        drift = 0.00045
                        ltq = int(rng.integers(190, 270))
                    else:
                        drift = 0.00005
                elif scenario in {"BEAR_ORB_TREND", "BEAR_ORB_GAP"}:
                    if s < 10:
                        drift = 0.00050
                    elif s < 22:
                        drift = -0.00060
                    elif s < orb_steps:
                        drift = 0.00035
                    elif s < orb_steps + 10:
                        drift = -0.00010
                    elif s < orb_steps + 20:
                        drift = -0.00065
                        ltq = int(rng.integers(180, 260))
                    elif s < orb_steps + 90:
                        drift = -0.00018
                    else:
                        drift = math.cos(s * 0.08) * 0.00018
                elif scenario == "BULL_ORB_LATE_FADE":
                    if s < 10:
                        drift = -0.00045
                    elif s < 22:
                        drift = 0.00055
                    elif s < orb_steps:
                        drift = -0.00030
                    elif s < orb_steps + 10:
                        drift = 0.00010
                    elif s < orb_steps + 20:
                        drift = 0.00060
                        ltq = int(rng.integers(180, 260))
                    elif s < orb_steps + 65:
                        # Failed breakout reversal hitting stop-loss
                        drift = -0.00045
                    else:
                        drift = 0.00010
                elif scenario in {"MEAN_REVERT_SWING", "MEAN_REVERT_DOUBLE"}:
                    noise_scale = 0.00022
                    if s < mr_start_steps:
                        # Balanced morning oscillation keeping ADX < 22
                        drift = math.sin(s * 0.35) * 0.00045
                    else:
                        # Push to -2 sigma VWAP & RSI <= 28, snap back, and optionally +2 sigma
                        cycle = (s - mr_start_steps) % 84
                        if cycle < 18:
                            drift = -0.00080
                        elif cycle < 42:
                            drift = 0.00065
                        elif scenario == "MEAN_REVERT_DOUBLE" and cycle < 60:
                            drift = 0.00075
                        elif scenario == "MEAN_REVERT_DOUBLE":
                            drift = -0.00075
                        else:
                            drift = math.sin(s * 0.3) * 0.00020
                else:  # CHOP_SQUEEZE
                    noise_scale = 0.00014
                    drift = math.sin(s * 0.75) * 0.00018

                ret = drift + float(rng.normal(0.0, noise_scale))
                px = _round_tick(px * (1.0 + ret), inst.tick_size)
                cum_vol += ltq
                path.append((px, ltq, cum_vol))

            spot_prices[inst.symbol] = path[-1][0]
            sym_paths[inst.symbol] = path

        # Emit ticks interleaved chronologically across all symbols
        for s in range(steps_per_day):
            ts_ns = day_open_ns + s * step_sec * 1_000_000_000
            for inst in unique_insts:
                px, ltq, cum_vol = sym_paths[inst.symbol][s]
                spread = inst.tick_size if px < 1500 else inst.tick_size * 2
                all_ticks.append(
                    Tick(
                        token=inst.token,
                        symbol=inst.symbol,
                        exchange=inst.exchange,
                        ltp=px,
                        ltq=ltq,
                        volume=cum_vol,
                        oi=0,
                        bid=_round_tick(px - spread / 2, inst.tick_size),
                        ask=_round_tick(px + spread / 2, inst.tick_size),
                        bid_qty=int(rng.integers(100, 1200)),
                        ask_qty=int(rng.integers(100, 1200)),
                        atp=px,
                        exchange_ts_ns=ts_ns,
                        recv_ts_ns=ts_ns,
                    )
                )

    return all_ticks, trading_days


def print_backtest_report(report: BacktestReport, trading_days: list[date], tick_count: int, elapsed_sec: float) -> None:
    ret_pct = ((report.ending_capital - report.starting_capital) / report.starting_capital) * 100.0
    print("=" * 84)
    print("  KOTAK NEO ALGO PLATFORM — HISTORICAL-STYLE MULTI-DAY BACKTEST REPORT")
    print("=" * 84)
    print(f"  Period            : {trading_days[0].isoformat()} to {trading_days[-1].isoformat()} ({len(trading_days)} NSE trading days)")
    print(f"  Ticks Replayed    : {tick_count:,} across 6 NSE_CM symbols ({elapsed_sec:.2f}s wall time)")
    print(f"  Starting Capital  : ₹{report.starting_capital:,.2f}")
    print(f"  Ending Capital    : ₹{report.ending_capital:,.2f} ({ret_pct:+.2f}%)")
    print(f"  Gross P&L         : ₹{report.gross_pnl:+,.2f}")
    print(f"  Total Statutory   : ₹{report.total_charges:,.2f}  (STT + NSE Txn + SEBI + Stamp + 18% GST)")
    print(f"  Net Realized P&L  : ₹{report.net_pnl:+,.2f}")
    print(f"  Total Trades      : {report.total_trades}  (Wins: {report.winning_trades} | Losses: {report.losing_trades} | Win Rate: {report.win_rate_pct:.2f}%)")
    print(f"  Profit Factor     : {report.profit_factor:.2f}")
    print(f"  Max Drawdown      : ₹{report.max_drawdown_inr:,.2f} ({report.max_drawdown_pct:.2f}%)")
    print(f"  Sharpe Ratio      : {report.sharpe_ratio:.2f}")

    # Strategy breakdown
    by_strat: dict[str, list] = defaultdict(list)
    by_sym: dict[str, list] = defaultdict(list)
    by_reason: dict[str, int] = defaultdict(int)
    stt_total = txn_total = sebi_total = ipft_total = gst_total = stamp_total = brok_total = 0.0

    for t in report.trades:
        by_strat[t.strategy_id].append(t)
        by_sym[t.symbol].append(t)
        by_reason[t.reason] += 1
        stt_total += t.charges.stt
        txn_total += t.charges.exchange_txn
        sebi_total += t.charges.sebi_fee
        ipft_total += t.charges.ipft
        gst_total += t.charges.gst
        stamp_total += t.charges.stamp_duty
        brok_total += t.charges.brokerage

    print("-" * 84)
    print("  STRATEGY BREAKDOWN")
    for strat_id, trades in sorted(by_strat.items()):
        w = sum(1 for t in trades if t.net_pnl > 0)
        wr = (w / len(trades) * 100.0) if trades else 0.0
        net = sum(t.net_pnl for t in trades)
        gross = sum(t.gross_pnl for t in trades)
        print(f"  - {strat_id:<22}: {len(trades):>3} trades | WinRate={wr:>5.1f}% | Gross=₹{gross:>+9,.2f} | Net=₹{net:>+9,.2f}")

    print("-" * 84)
    print("  SYMBOL BREAKDOWN")
    for sym, trades in sorted(by_sym.items()):
        w = sum(1 for t in trades if t.net_pnl > 0)
        net = sum(t.net_pnl for t in trades)
        print(f"  - {sym:<15}: {len(trades):>3} trades | Wins={w:>2}/{len(trades):<2} | Net=₹{net:>+9,.2f}")

    print("-" * 84)
    print("  EXIT REASONS & STATUTORY CHARGES")
    print("  Exit Reasons      :", ", ".join(f"{k}={v}" for k, v in sorted(by_reason.items())))
    print(
        f"  Charge Components : Brokerage=₹{brok_total:,.2f} | STT=₹{stt_total:,.2f} | "
        f"NSE=₹{txn_total:,.2f} | SEBI+IPFT=₹{sebi_total + ipft_total:,.2f} | "
        f"Stamp=₹{stamp_total:,.2f} | GST=₹{gst_total:,.2f}"
    )

    print("  SAMPLE TRADES (FIRST 15)")
    if report.trades:
        print(f"  {'DATE/TIME IST':<17} {'SYMBOL':<13} {'SIDE':<5} {'QTY':>5} {'ENTRY':>9} {'EXIT':>9} {'NET P&L':>10}  {'REASON'}")
        for t in report.trades[:15]:
            dt_str = datetime.fromtimestamp(t.entry_ts_ns / 1e9, tz=IST).strftime("%m-%d %H:%M")
            print(
                f"  {dt_str:<17} {t.symbol:<13} {t.side:<5} {t.quantity:>5} "
                f"{t.entry_price:>9.2f} {t.exit_price:>9.2f} {t.net_pnl:>+10.2f}  {t.reason}"
            )
    print("=" * 84)


async def run_default_backtest() -> BacktestReport:
    configure_logging("WARNING")
    settings = load_settings()
    clock = MarketClock(settings.schedule)

    instruments: dict[str, Instrument] = {}
    for idx, sym_cfg in enumerate(settings.universe, start=1):
        inst = Instrument(
            exchange=Exchange(sym_cfg.exchange),
            token=sym_cfg.token or str(2800 + idx),
            symbol=sym_cfg.symbol,
            trading_symbol=sym_cfg.trading_symbol,
            lot_size=sym_cfg.lot_size,
            tick_size=sym_cfg.tick_size,
            freeze_qty=sym_cfg.freeze_qty,
        )
        instruments[inst.symbol] = inst

    ticks, trading_days = generate_historical_style_ticks(instruments, clock, num_days=10)
    engine = BacktestEngine(settings=settings, segment=SegmentType.EQUITY_INTRADAY)

    t0 = py_time.perf_counter()
    report = await engine.run(ticks=ticks, instruments=instruments)
    elapsed = py_time.perf_counter() - t0

    print_backtest_report(report, trading_days, len(ticks), elapsed)

    # Risk Firewall audit summary
    from backend.core.models import OrderStatus

    orders = engine._order_mgr.all_orders()
    rejected = [o for o in orders if o.status == OrderStatus.RISK_REJECTED]
    filled = [o for o in orders if o.status == OrderStatus.FILLED]
    rej_reasons: dict[str, int] = defaultdict(int)
    for r in rejected:
        rej_reasons[r.rejection_reason or "UNKNOWN"] += 1
    print(f"  Order Audit       : Total={len(orders)} | Filled={len(filled)} | RiskRejected={len(rejected)}")
    if rej_reasons:
        print("  Risk Rejections   :", ", ".join(f"{k}={v}" for k, v in sorted(rej_reasons.items())))
    print("=" * 84)
    return report


if __name__ == "__main__":
    asyncio.run(run_default_backtest())
