from __future__ import annotations

from datetime import date, datetime, time
import time as py_time
from zoneinfo import ZoneInfo

from backend.core.config import ScheduleConfig
from backend.core.models import MarketPhase

IST = ZoneInfo("Asia/Kolkata")


def _parse_hms(value: str) -> time:
    parts = [int(p) for p in value.split(":")]
    return time(hour=parts[0], minute=parts[1], second=parts[2] if len(parts) > 2 else 0)


class MarketClock:
    """IST Exchange Clock & Market Session Guard.

    Supports both live wall-clock time (`simulated_ns=None`) and deterministic
    simulated timestamps during backtests (`set_simulated_ns`).
    """

    def __init__(self, schedule: ScheduleConfig | None = None) -> None:
        self._schedule = schedule or ScheduleConfig()
        self._holidays: set[date] = {
            date.fromisoformat(d) for d in self._schedule.nse_holidays_2026
        }
        self._special_trading_days: set[date] = set()
        self._simulated_ns: int | None = None

        self.bootstrap_time = _parse_hms(self._schedule.bootstrap_time_ist)
        self.pre_open_start = time(9, 0, 0)
        self.market_open = _parse_hms(self._schedule.market_open_ist)
        self.orb_end = _parse_hms(self._schedule.orb_end_ist)
        self.new_entry_cutoff = _parse_hms(self._schedule.new_entry_cutoff_ist)
        self.auto_square_off = _parse_hms(self._schedule.auto_square_off_ist)
        self.market_close = _parse_hms(self._schedule.market_close_ist)
        self.eod_report_time = _parse_hms(self._schedule.eod_report_ist)

    def set_simulated_ns(self, ts_ns: int | None) -> None:
        self._simulated_ns = ts_ns

    def add_holiday(self, day: date) -> None:
        self._holidays.add(day)

    def add_special_trading_day(self, day: date) -> None:
        self._special_trading_days.add(day)

    def now_ns(self) -> int:
        if self._simulated_ns is not None:
            return self._simulated_ns
        return py_time.time_ns()

    def perf_ns(self) -> int:
        return py_time.perf_counter_ns()

    def now_ist(self) -> datetime:
        ts_sec = self.now_ns() / 1_000_000_000
        return datetime.fromtimestamp(ts_sec, tz=IST)

    def dt_ist_from_ns(self, ts_ns: int) -> datetime:
        return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=IST)

    def is_trading_day(self, day: date | None = None) -> bool:
        d = day or self.now_ist().date()
        if d in self._special_trading_days:
            return True
        if d.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        if d in self._holidays:
            return False
        return True

    def current_phase(self, ts_ns: int | None = None) -> MarketPhase:
        dt = self.dt_ist_from_ns(ts_ns) if ts_ns is not None else self.now_ist()
        if not self.is_trading_day(dt.date()):
            return MarketPhase.CLOSED

        t = dt.time()
        if t < self.pre_open_start or t >= self.market_close:
            return MarketPhase.CLOSED
        if self.pre_open_start <= t < self.market_open:
            return MarketPhase.PRE_OPEN
        if self.market_open <= t < self.orb_end:
            return MarketPhase.ORB_WINDOW
        if self.orb_end <= t < self.new_entry_cutoff:
            return MarketPhase.CONTINUOUS
        if self.new_entry_cutoff <= t < self.auto_square_off:
            return MarketPhase.ENTRY_CUTOFF
        return MarketPhase.SQUARE_OFF

    def is_market_open(self, ts_ns: int | None = None) -> bool:
        phase = self.current_phase(ts_ns)
        return phase in {
            MarketPhase.ORB_WINDOW,
            MarketPhase.CONTINUOUS,
            MarketPhase.ENTRY_CUTOFF,
            MarketPhase.SQUARE_OFF,
        }

    def can_open_new_positions(self, ts_ns: int | None = None) -> bool:
        phase = self.current_phase(ts_ns)
        return phase in {MarketPhase.ORB_WINDOW, MarketPhase.CONTINUOUS}

    def is_square_off_time(self, ts_ns: int | None = None) -> bool:
        dt = self.dt_ist_from_ns(ts_ns) if ts_ns is not None else self.now_ist()
        if not self.is_trading_day(dt.date()):
            return False
        return self.auto_square_off <= dt.time() < self.market_close

    def seconds_until_ist(self, target: time) -> float:
        now = self.now_ist()
        target_dt = datetime.combine(now.date(), target, tzinfo=IST)
        delta = (target_dt - now).total_seconds()
        return max(0.0, delta)
