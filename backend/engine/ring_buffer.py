from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.core.models import Bar, Tick

TIMEFRAMES_SEC: tuple[int, ...] = (60, 180, 300, 900)  # 1m, 3m, 5m, 15m


class OHLCVRingBuffer:
    """Pre-allocated fixed-capacity circular buffer for zero-reallocation OHLCV storage."""

    def __init__(self, capacity: int = 512) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._head = 0
        self._size = 0

        self.timestamps_ns: NDArray[np.int64] = np.zeros(capacity, dtype=np.int64)
        self.open: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.high: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.low: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.close: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.volume: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.vwap: NDArray[np.float64] = np.zeros(capacity, dtype=np.float64)
        self.tick_count: NDArray[np.int64] = np.zeros(capacity, dtype=np.int64)

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self._head = 0
        self._size = 0

    def append_bar(self, bar: Bar) -> None:
        idx = self._head
        self.timestamps_ns[idx] = bar.open_ts_ns
        self.open[idx] = bar.open
        self.high[idx] = bar.high
        self.low[idx] = bar.low
        self.close[idx] = bar.close
        self.volume[idx] = float(bar.volume)
        self.vwap[idx] = bar.vwap
        self.tick_count[idx] = bar.tick_count

        self._head = (self._head + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def _ordered_indices(self) -> NDArray[np.int64]:
        if self._size < self.capacity:
            return np.arange(self._size, dtype=np.int64)
        tail = np.arange(self._head, self.capacity, dtype=np.int64)
        front = np.arange(0, self._head, dtype=np.int64)
        return np.concatenate((tail, front))

    def to_arrays(self) -> dict[str, NDArray[Any]]:  # type: ignore[name-defined]
        if self._size == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            return {
                "timestamps_ns": empty_i,
                "open": empty_f,
                "high": empty_f,
                "low": empty_f,
                "close": empty_f,
                "volume": empty_f,
                "vwap": empty_f,
                "tick_count": empty_i,
            }
        if self._size < self.capacity:
            s = slice(0, self._size)
            return {
                "timestamps_ns": self.timestamps_ns[s].copy(),
                "open": self.open[s].copy(),
                "high": self.high[s].copy(),
                "low": self.low[s].copy(),
                "close": self.close[s].copy(),
                "volume": self.volume[s].copy(),
                "vwap": self.vwap[s].copy(),
                "tick_count": self.tick_count[s].copy(),
            }
        idx = self._ordered_indices()
        return {
            "timestamps_ns": self.timestamps_ns[idx],
            "open": self.open[idx],
            "high": self.high[idx],
            "low": self.low[idx],
            "close": self.close[idx],
            "volume": self.volume[idx],
            "vwap": self.vwap[idx],
            "tick_count": self.tick_count[idx],
        }


class _ActiveBarState:
    __slots__ = (
        "bucket_ts_ns",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "pv_sum",
        "tick_count",
    )

    def __init__(self, bucket_ts_ns: int, price: float, vol: int) -> None:
        self.bucket_ts_ns = bucket_ts_ns
        self.open = price
        self.high = price
        self.low = price
        self.close = price
        self.volume = vol
        self.pv_sum = price * vol
        self.tick_count = 1

    def update(self, price: float, vol: int) -> None:
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price
        self.volume += vol
        self.pv_sum += price * vol
        self.tick_count += 1

    def to_bar(self, token: str, symbol: str, tf_sec: int, is_closed: bool) -> Bar:
        vwap = (self.pv_sum / self.volume) if self.volume > 0 else self.close
        return Bar(
            token=token,
            symbol=symbol,
            timeframe_sec=tf_sec,
            open_ts_ns=self.bucket_ts_ns,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            vwap=vwap,
            tick_count=self.tick_count,
            is_closed=is_closed,
        )


class MultiTimeframeBarManager:
    """Aggregates raw ticks into 1m, 3m, 5m, and 15m pre-allocated NumPy ring buffers."""

    def __init__(
        self,
        capacity: int = 512,
        timeframes: tuple[int, ...] = TIMEFRAMES_SEC,
    ) -> None:
        self.capacity = capacity
        self.timeframes = timeframes
        # symbol -> timeframe_sec -> OHLCVRingBuffer
        self._buffers: dict[str, dict[int, OHLCVRingBuffer]] = {}
        # symbol -> timeframe_sec -> _ActiveBarState
        self._active: dict[str, dict[int, _ActiveBarState]] = {}
        # symbol -> last observed cumulative day volume
        self._last_day_vol: dict[str, int] = {}

    def reset_daily(self) -> None:
        self._buffers.clear()
        self._active.clear()
        self._last_day_vol.clear()

    def _ensure_symbol(self, symbol: str) -> None:
        if symbol not in self._buffers:
            self._buffers[symbol] = {
                tf: OHLCVRingBuffer(self.capacity) for tf in self.timeframes
            }
            self._active[symbol] = {}

    def get_buffer(self, symbol: str, timeframe_sec: int) -> OHLCVRingBuffer | None:
        return self._buffers.get(symbol, {}).get(timeframe_sec)

    def get_active_bar(self, symbol: str, timeframe_sec: int) -> Bar | None:
        state = self._active.get(symbol, {}).get(timeframe_sec)
        if state is None:
            return None
        return state.to_bar(token="", symbol=symbol, tf_sec=timeframe_sec, is_closed=False)

    def on_tick(self, tick: Tick) -> list[Bar]:
        """Update all timeframe bars for tick.symbol; return any newly closed Bars."""
        self._ensure_symbol(tick.symbol)
        ts_ns = tick.exchange_ts_ns or tick.recv_ts_ns

        # Compute incremental tick volume from cumulative day volume if available
        if tick.volume > 0:
            prev_vol = self._last_day_vol.get(tick.symbol, tick.volume)
            delta_vol = max(0, tick.volume - prev_vol)
            if delta_vol == 0 and tick.ltq > 0:
                delta_vol = tick.ltq
            self._last_day_vol[tick.symbol] = tick.volume
        else:
            delta_vol = max(0, tick.ltq)

        closed_bars: list[Bar] = []
        active_map = self._active[tick.symbol]
        buf_map = self._buffers[tick.symbol]

        for tf in self.timeframes:
            tf_ns = tf * 1_000_000_000
            bucket_ns = (ts_ns // tf_ns) * tf_ns
            cur = active_map.get(tf)

            if cur is None:
                active_map[tf] = _ActiveBarState(bucket_ns, tick.ltp, delta_vol)
            elif bucket_ns > cur.bucket_ts_ns:
                closed = cur.to_bar(
                    token=tick.token,
                    symbol=tick.symbol,
                    tf_sec=tf,
                    is_closed=True,
                )
                buf_map[tf].append_bar(closed)
                closed_bars.append(closed)
                active_map[tf] = _ActiveBarState(bucket_ns, tick.ltp, delta_vol)
            else:
                cur.update(tick.ltp, delta_vol)

        return closed_bars
