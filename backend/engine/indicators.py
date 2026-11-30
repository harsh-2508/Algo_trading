from __future__ import annotations

from typing import Any, Callable, TypeVar

import numpy as np
from numpy.typing import NDArray

F = TypeVar("F", bound=Callable[..., Any])

try:
    from numba import njit
except ImportError:  # pragma: no cover - local fallback if numba is absent
    def njit(*args: Any, **kwargs: Any) -> Callable[[F], F]:
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(fn: F) -> F:
            return fn

        return decorator


@njit(cache=True)
def ema_step(prev_ema: float, value: float, period: int) -> float:
    """O(1) incremental Exponential Moving Average update."""
    alpha = 2.0 / (period + 1.0)
    if np.isnan(prev_ema):
        return value
    return alpha * value + (1.0 - alpha) * prev_ema


@njit(cache=True)
def ema_series(values: NDArray[np.float64], period: int) -> NDArray[np.float64]:
    """Vectorized EMA series initialized via SMA over first `period` elements."""
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    if n == 0 or period <= 0 or n < period:
        return out

    sma = 0.0
    for i in range(period):
        sma += values[i]
    sma /= period
    out[period - 1] = sma

    alpha = 2.0 / (period + 1.0)
    prev = sma
    for i in range(period, n):
        prev = alpha * values[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


@njit(cache=True)
def vwap_step(
    cum_pv: float,
    cum_vol: float,
    cum_pv2: float,
    typical_price: float,
    bar_volume: float,
) -> tuple[float, float, float, float, float]:
    """O(1) incremental intraday VWAP and volume-weighted standard deviation."""
    if bar_volume <= 0.0:
        vwap = (cum_pv / cum_vol) if cum_vol > 0.0 else typical_price
        var = ((cum_pv2 / cum_vol) - (vwap * vwap)) if cum_vol > 0.0 else 0.0
        std = np.sqrt(var) if var > 0.0 else 0.0
        return cum_pv, cum_vol, cum_pv2, vwap, std

    new_pv = cum_pv + typical_price * bar_volume
    new_vol = cum_vol + bar_volume
    new_pv2 = cum_pv2 + (typical_price * typical_price) * bar_volume
    vwap = new_pv / new_vol
    var = (new_pv2 / new_vol) - (vwap * vwap)
    std = np.sqrt(var) if var > 0.0 else 0.0
    return new_pv, new_vol, new_pv2, vwap, std


@njit(cache=True)
def vwap_series_with_bands(
    high: NDArray[np.float64],
    low: NDArray[np.float64],
    close: NDArray[np.float64],
    volume: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Intraday cumulative VWAP with +/-1 sigma and +/-2 sigma bands + z-score."""
    n = close.shape[0]
    vwap = np.empty(n, dtype=np.float64)
    u1 = np.empty(n, dtype=np.float64)
    l1 = np.empty(n, dtype=np.float64)
    u2 = np.empty(n, dtype=np.float64)
    l2 = np.empty(n, dtype=np.float64)
    z = np.empty(n, dtype=np.float64)

    cum_pv = 0.0
    cum_vol = 0.0
    cum_pv2 = 0.0

    for i in range(n):
        tp = (high[i] + low[i] + close[i]) / 3.0
        vol = volume[i] if volume[i] > 0.0 else 0.0
        cum_pv, cum_vol, cum_pv2, cur_vwap, std = vwap_step(
            cum_pv, cum_vol, cum_pv2, tp, vol
        )
        vwap[i] = cur_vwap
        u1[i] = cur_vwap + std
        l1[i] = cur_vwap - std
        u2[i] = cur_vwap + 2.0 * std
        l2[i] = cur_vwap - 2.0 * std
        z[i] = ((close[i] - cur_vwap) / std) if std > 1e-9 else 0.0

    return vwap, u1, l1, u2, l2, z


@njit(cache=True)
def atr_step(
    prev_atr: float,
    prev_close: float,
    high: float,
    low: float,
    period: int,
) -> float:
    """O(1) Wilder's ATR update step."""
    tr1 = high - low
    tr2 = abs(high - prev_close)
    tr3 = abs(low - prev_close)
    tr = max(tr1, max(tr2, tr3))
    if np.isnan(prev_atr):
        return tr
    return ((prev_atr * (period - 1)) + tr) / period


@njit(cache=True)
def atr_wilder(
    high: NDArray[np.float64],
    low: NDArray[np.float64],
    close: NDArray[np.float64],
    period: int = 14,
) -> NDArray[np.float64]:
    """Wilder's Average True Range."""
    n = close.shape[0]
    atr = np.empty(n, dtype=np.float64)
    atr[:] = np.nan
    if n < period + 1 or period <= 0:
        return atr

    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))

    init_sum = 0.0
    for i in range(1, period + 1):
        init_sum += tr[i]
    prev = init_sum / period
    atr[period] = prev

    for i in range(period + 1, n):
        prev = ((prev * (period - 1)) + tr[i]) / period
        atr[i] = prev
    return atr


@njit(cache=True)
def rsi_wilder(close: NDArray[np.float64], period: int = 14) -> NDArray[np.float64]:
    """Wilder's Relative Strength Index (0-100)."""
    n = close.shape[0]
    rsi = np.empty(n, dtype=np.float64)
    rsi[:] = np.nan
    if n <= period or period <= 0:
        return rsi

    gain_sum = 0.0
    loss_sum = 0.0
    for i in range(1, period + 1):
        diff = close[i] - close[i - 1]
        if diff > 0.0:
            gain_sum += diff
        else:
            loss_sum -= diff

    avg_gain = gain_sum / period
    avg_loss = loss_sum / period

    if avg_loss == 0.0:
        rsi[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period + 1, n):
        diff = close[i] - close[i - 1]
        gain = diff if diff > 0.0 else 0.0
        loss = -diff if diff < 0.0 else 0.0
        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period
        if avg_loss == 0.0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


@njit(cache=True)
def supertrend(
    high: NDArray[np.float64],
    low: NDArray[np.float64],
    close: NDArray[np.float64],
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[
    NDArray[np.int8],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Supertrend indicator returning (direction [+1/-1], line, upper_band, lower_band)."""
    n = close.shape[0]
    direction = np.zeros(n, dtype=np.int8)
    line = np.empty(n, dtype=np.float64)
    upper = np.empty(n, dtype=np.float64)
    lower = np.empty(n, dtype=np.float64)
    line[:] = np.nan
    upper[:] = np.nan
    lower[:] = np.nan

    atr = atr_wilder(high, low, close, period)
    if n <= period:
        return direction, line, upper, lower

    for i in range(period, n):
        hl2 = 0.5 * (high[i] + low[i])
        basic_upper = hl2 + multiplier * atr[i]
        basic_lower = hl2 - multiplier * atr[i]

        if i == period:
            upper[i] = basic_upper
            lower[i] = basic_lower
            if close[i] >= basic_lower:
                direction[i] = 1
                line[i] = lower[i]
            else:
                direction[i] = -1
                line[i] = upper[i]
            continue

        prev_u = upper[i - 1]
        prev_l = lower[i - 1]

        if basic_upper < prev_u or close[i - 1] > prev_u:
            upper[i] = basic_upper
        else:
            upper[i] = prev_u

        if basic_lower > prev_l or close[i - 1] < prev_l:
            lower[i] = basic_lower
        else:
            lower[i] = prev_l

        prev_dir = direction[i - 1]
        if prev_dir == 1:
            if close[i] < lower[i]:
                direction[i] = -1
                line[i] = upper[i]
            else:
                direction[i] = 1
                line[i] = lower[i]
        else:
            if close[i] > upper[i]:
                direction[i] = 1
                line[i] = lower[i]
            else:
                direction[i] = -1
                line[i] = upper[i]

    return direction, line, upper, lower


@njit(cache=True)
def adx_di(
    high: NDArray[np.float64],
    low: NDArray[np.float64],
    close: NDArray[np.float64],
    period: int = 14,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Wilder's ADX, +DI, and -DI."""
    n = close.shape[0]
    adx = np.empty(n, dtype=np.float64)
    plus_di = np.empty(n, dtype=np.float64)
    minus_di = np.empty(n, dtype=np.float64)
    adx[:] = np.nan
    plus_di[:] = np.nan
    minus_di[:] = np.nan

    if n < (2 * period + 1) or period <= 0:
        return adx, plus_di, minus_di

    tr = np.zeros(n, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))

        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        plus_dm[i] = up if (up > dn and up > 0.0) else 0.0
        minus_dm[i] = dn if (dn > up and dn > 0.0) else 0.0

    tr_s = 0.0
    pdm_s = 0.0
    mdm_s = 0.0
    for i in range(1, period + 1):
        tr_s += tr[i]
        pdm_s += plus_dm[i]
        mdm_s += minus_dm[i]

    dx = np.empty(n, dtype=np.float64)
    dx[:] = np.nan

    for i in range(period, n):
        if i > period:
            tr_s = tr_s - (tr_s / period) + tr[i]
            pdm_s = pdm_s - (pdm_s / period) + plus_dm[i]
            mdm_s = mdm_s - (mdm_s / period) + minus_dm[i]

        pdi = (100.0 * pdm_s / tr_s) if tr_s > 0.0 else 0.0
        mdi = (100.0 * mdm_s / tr_s) if tr_s > 0.0 else 0.0
        plus_di[i] = pdi
        minus_di[i] = mdi
        denom = pdi + mdi
        dx[i] = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0

    dx_sum = 0.0
    start_adx = 2 * period - 1
    for i in range(period, start_adx + 1):
        dx_sum += dx[i]
    prev_adx = dx_sum / period
    adx[start_adx] = prev_adx

    for i in range(start_adx + 1, n):
        prev_adx = ((prev_adx * (period - 1)) + dx[i]) / period
        adx[i] = prev_adx

    return adx, plus_di, minus_di


@njit(cache=True)
def compute_orb_levels(
    timestamps_ns: NDArray[np.int64],
    high: NDArray[np.float64],
    low: NDArray[np.float64],
    orb_start_ns: int,
    orb_end_ns: int,
) -> tuple[float, float, float, bool]:
    """Compute Opening Range High/Low/Range between orb_start_ns and orb_end_ns."""
    n = timestamps_ns.shape[0]
    orb_high = -1.0
    orb_low = 1e18
    found = False
    passed_end = False

    for i in range(n):
        ts = timestamps_ns[i]
        if ts >= orb_end_ns:
            passed_end = True
        if orb_start_ns <= ts < orb_end_ns:
            if high[i] > orb_high:
                orb_high = high[i]
            if low[i] < orb_low:
                orb_low = low[i]
            found = True

    if not found:
        return np.nan, np.nan, np.nan, False
    return orb_high, orb_low, orb_high - orb_low, passed_end
