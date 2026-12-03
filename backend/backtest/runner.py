from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import date, datetime, time, timedelta
import math
import time as py_time

import numpy as np

from backend.backtest.charges import ChargeRates, SegmentType
from backend.backtest.engine import BacktestEngine, BacktestReport
from backend.core.clock import IST, MarketClock
from backend.core.config import load_settings
from backend.core.logger import configure_logging
from backend.core.models import Exchange, Instrument, OrderStatus, Tick


_BASE_PRICES: dict[str, float] = {
    "RELIANCE": 2950.0,
    "HDFCBANK": 1720.0,
    "ICICIBANK": 1280.0,
    "INFY": 1860.0,
    "TCS": 4120.0,
    "SBIN": 825.0,
}

# Realistic intraday market regimes cycled across days & symbols:
# exercises ORB_VWAP_Momentum, VWAP_Pullback (1m), VWAP_MeanReversion (3m),
# Chop filter, protective SL, trailing stops, and 15:12 IST square-off.
_DAY_REGIMES = [
    "BULL_ORB_TREND",
    "VWAP_PULLBACK_UP",
    "MEAN_REVERT_SWING",
    "BEAR_ORB_TREND",
    "VWAP_PULLBACK_DOWN",
    "CHOP_SQUEEZE",
    "BULL_ORB_LATE_FADE",
    "MEAN_REVERT_DOUBLE",
    "BULL_ORB_STRONG",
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
    num_days: int = 20,
    start_date: date = date(2026, 11, 2),
    step_sec: int = 30,
    seed: int = 42,
) -> tuple[list[Tick], list[date]]:
    """Generate realistic multi-day NSE intraday tick stream (builds 1m/3m/5m/15m bars)."""
    rng = np.random.default_rng(seed)
    trading_days = _next_trading_days(clock, start_date, num_days)
    unique_insts = list({i.token: i for i in instruments.values()}.values())

    spot_prices = {inst.symbol: _BASE_PRICES.get(inst.symbol, 1500.0) for inst in unique_insts}
    all_ticks: list[Tick] = []

    session_seconds = (15 * 60 + 20 - (9 * 60 + 15)) * 60
    steps_per_day = session_seconds // step_sec

    for day_idx, day in enumerate(trading_days):
        day_open_dt = datetime.combine(day, time(9, 15, 0), tzinfo=IST)
        day_open_ns = int(day_open_dt.timestamp() * 1_000_000_000)

        sym_paths: dict[str, list[tuple[float, int, int]]] = {}
        for sym_idx, inst in enumerate(unique_insts):
            scenario = _DAY_REGIMES[(day_idx + sym_idx * 2) % len(_DAY_REGIMES)]
            base = spot_prices[inst.symbol]
            px = base * (1.0 + float(rng.normal(0.0, 0.0022)))
            cum_vol = 0
            path: list[tuple[float, int, int]] = []

            orb_steps = (15 * 60) // step_sec
            mr_start_steps = (90 * 60) // step_sec
            pb_start_steps = (65 * 60) // step_sec  # After 30+ 1m bars establish rising/falling VWAP

            for s in range(steps_per_day):
                ltq = int(rng.integers(55, 115))
                drift = 0.0
                noise_scale = 0.00028

                if scenario in {"BULL_ORB_TREND", "BULL_ORB_STRONG"}:
                    if s < 10:
                        drift = -0.00050
                    elif s < 22:
                        drift = 0.00060
                    elif s < orb_steps:
                        drift = -0.00035
                    elif s < orb_steps + 10:
                        drift = 0.00010
                    elif s < orb_steps + 20:
                        drift = 0.00060 if scenario != "BULL_ORB_STRONG" else 0.00075
                        ltq = int(rng.integers(180, 260))
                    elif s < orb_steps + 90:
                        drift = 0.00020 if scenario == "BULL_ORB_STRONG" else 0.00014
                    else:
                        drift = math.sin(s * 0.08) * 0.00018
                elif scenario == "VWAP_PULLBACK_UP":
                    noise_scale = 0.00020
                    if s < pb_start_steps:
                        # Steady morning uptrend establishing ADX > 23 & rising VWAP
                        drift = 0.00014 + math.sin(s * 0.25) * 0.00015
                    elif s < pb_start_steps + 8:
                        # Controlled 4-minute pullback into rising VWAP zone
                        drift = -0.00055
                    elif s < pb_start_steps + 14:
                        # Reclaim bounce off VWAP with volume
                        drift = 0.00045
                        ltq = int(rng.integers(140, 210))
                    elif s < pb_start_steps + 75:
                        drift = 0.00018
                    else:
                        drift = math.sin(s * 0.1) * 0.00015
                elif scenario == "VWAP_PULLBACK_DOWN":
                    noise_scale = 0.00020
                    if s < pb_start_steps:
                        drift = -0.00014 + math.sin(s * 0.25) * 0.00015
                    elif s < pb_start_steps + 8:
                        drift = 0.00055
                    elif s < pb_start_steps + 14:
                        drift = -0.00045
                        ltq = int(rng.integers(140, 210))
                    elif s < pb_start_steps + 75:
                        drift = -0.00018
                    else:
                        drift = math.sin(s * 0.1) * 0.00015
                elif scenario == "TREND_HOLD_1512":
                    if s < 10:
                        drift = -0.00045
                    elif s < 22:
                        drift = 0.00055
                    elif s < orb_steps:
                        drift = -0.00030
                    elif s < int(steps_per_day * 0.82):
                        drift = math.sin(s * 0.16) * 0.00015
                    elif s < int(steps_per_day * 0.86):
                        drift = 0.00045
                        ltq = int(rng.integers(190, 270))
                    else:
                        drift = 0.00005
                elif scenario == "BEAR_ORB_TREND":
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
                        drift = -0.00045
                    else:
                        drift = 0.00010
                elif scenario in {"MEAN_REVERT_SWING", "MEAN_REVERT_DOUBLE"}:
                    noise_scale = 0.00022
                    if s < mr_start_steps:
                        drift = math.sin(s * 0.35) * 0.00045
                    else:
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


def print_backtest_report(
    title: str,
    report: BacktestReport,
    trading_days: list[date],
    tick_count: int,
    elapsed_sec: float,
    engine: BacktestEngine | None = None,
) -> None:
    ret_pct = ((report.ending_capital - report.starting_capital) / report.starting_capital) * 100.0
    avg_notional = (
        float(np.mean([t.entry_price * t.quantity for t in report.trades]))
        if report.trades
        else 0.0
    )
    cost_drag_pct = (
        (report.total_charges / sum(t.entry_price * t.quantity for t in report.trades) * 100.0)
        if report.trades
        else 0.0
    )

    print("=" * 88)
    print(f"  {title}")
    print("=" * 88)
    print(
        f"  Period            : {trading_days[0].isoformat()} to {trading_days[-1].isoformat()} "
        f"({len(trading_days)} NSE trading days)"
    )
    print(f"  Ticks Replayed    : {tick_count:,} across 6 NSE_CM symbols ({elapsed_sec:.2f}s)")
    print(f"  Starting Capital  : ₹{report.starting_capital:,.2f} (Notional Cap enforced)")
    print(f"  Ending Capital    : ₹{report.ending_capital:,.2f} ({ret_pct:+.2f}%)")
    print(f"  Gross P&L         : ₹{report.gross_pnl:+,.2f}")
    print(
        f"  Total Statutory   : ₹{report.total_charges:,.2f} "
        f"(Avg Round-Trip Cost Drag: {cost_drag_pct:.3f}% on avg ₹{avg_notional:,.0f} pos)"
    )
    print(f"  Net Realized P&L  : ₹{report.net_pnl:+,.2f}")
    print(
        f"  Trades / Win Rate : {report.total_trades} "
        f"(W: {report.winning_trades} | L: {report.losing_trades} | {report.win_rate_pct:.2f}%)"
    )
    print(
        f"  Expectancy/Trade  : ₹{report.expectancy_inr:+.2f} ({report.expectancy_r:+.3f}R) | "
        f"AvgWin=₹{report.avg_win_inr:+.2f} | AvgLoss=₹{report.avg_loss_inr:+.2f} | "
        f"Payoff={report.payoff_ratio:.2f}"
    )
    print(
        f"  Risk Metrics      : ProfitFactor={report.profit_factor:.2f} | "
        f"MaxDD=₹{report.max_drawdown_inr:,.2f} ({report.max_drawdown_pct:.2f}%) | "
        f"Sharpe={report.sharpe_ratio:.2f}"
    )

    by_strat: dict[str, list] = defaultdict(list)
    by_reason: dict[str, int] = defaultdict(int)
    for t in report.trades:
        by_strat[t.strategy_id].append(t)
        by_reason[t.reason] += 1

    print("-" * 88)
    print("  STRATEGY BREAKDOWN (AFTER-COST EXPECTANCY)")
    for strat_id, trades in sorted(by_strat.items()):
        w = sum(1 for t in trades if t.net_pnl > 0)
        wr = (w / len(trades) * 100.0) if trades else 0.0
        net = sum(t.net_pnl for t in trades)
        exp = net / len(trades)
        exp_r = float(np.mean([t.r_multiple for t in trades]))
        print(
            f"  - {strat_id:<22}: {len(trades):>3} trades | WR={wr:>5.1f}% | "
            f"Net=₹{net:>+8,.2f} | Expectancy=₹{exp:>+6.2f} ({exp_r:+.2f}R)"
        )

    print("-" * 88)
    print("  EXIT REASONS      :", ", ".join(f"{k}={v}" for k, v in sorted(by_reason.items())))

    if engine is not None:
        orders = engine._order_mgr.all_orders()
        rejected = [o for o in orders if o.status == OrderStatus.RISK_REJECTED]
        rej_reasons: dict[str, int] = defaultdict(int)
        for r in rejected:
            key = (r.rejection_reason or "UNKNOWN").split(":")[0]
            rej_reasons[key] += 1
        print(
            f"  Risk Audit        : TotalOrders={len(orders)} | RiskRejected={len(rejected)}"
            + (
                (" -> " + ", ".join(f"{k}={v}" for k, v in sorted(rej_reasons.items())))
                if rej_reasons
                else ""
            )
        )
    print("=" * 88)


async def _run_slice(
    settings,
    instruments: dict[str, Instrument],
    ticks: list[Tick],
    days: list[date],
    title: str,
    flat_brokerage: bool = False,
) -> BacktestReport:
    rates = ChargeRates(flat_brokerage_mode=flat_brokerage)
    engine = BacktestEngine(
        settings=settings,
        segment=SegmentType.EQUITY_INTRADAY,
        charge_rates=rates,
    )
    t0 = py_time.perf_counter()
    report = await engine.run(ticks=ticks, instruments=instruments)
    elapsed = py_time.perf_counter() - t0
    print_backtest_report(title, report, days, len(ticks), elapsed, engine=engine)
    return report


async def run_default_backtest() -> tuple[BacktestReport, BacktestReport, BacktestReport]:
    configure_logging("ERROR")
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
            # Wide +/-20% circuit bands across 20-day continuous simulation
            lower_circuit=_round_tick(_BASE_PRICES.get(sym_cfg.symbol, 1500.0) * 0.80),
            upper_circuit=_round_tick(_BASE_PRICES.get(sym_cfg.symbol, 1500.0) * 1.20),
        )
        instruments[inst.symbol] = inst

    all_ticks, trading_days = generate_historical_style_ticks(
        instruments, clock, num_days=20, start_date=date(2026, 11, 2), step_sec=30, seed=42
    )
    split_day = trading_days[10]
    split_ns = int(datetime.combine(split_day, time(0, 0, 0), tzinfo=IST).timestamp() * 1e9)
    in_sample_ticks = [t for t in all_ticks if t.recv_ts_ns < split_ns]
    oos_ticks = [t for t in all_ticks if t.recv_ts_ns >= split_ns]

    is_report = await _run_slice(
        settings,
        instruments,
        in_sample_ticks,
        trading_days[:10],
        "WALK-FORWARD IN-SAMPLE (DAYS 1-10) — ₹10,000 CAP + 0.03% BROKERAGE",
        flat_brokerage=False,
    )
    oos_report = await _run_slice(
        settings,
        instruments,
        oos_ticks,
        trading_days[10:],
        "WALK-FORWARD OUT-OF-SAMPLE (DAYS 11-20) — ₹10,000 CAP + 0.03% BROKERAGE",
        flat_brokerage=False,
    )
    oos_flat_report = await _run_slice(
        settings,
        instruments,
        oos_ticks,
        trading_days[10:],
        "OUT-OF-SAMPLE COST STRESS TEST (DAYS 11-20) — FLAT ₹20/ORDER BROKERAGE",
        flat_brokerage=True,
    )
    return is_report, oos_report, oos_flat_report


if __name__ == "__main__":
    asyncio.run(run_default_backtest())
