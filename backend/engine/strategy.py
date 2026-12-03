from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, time
import uuid

import numpy as np

from backend.core.clock import IST, MarketClock
from backend.core.config import (
    MeanReversionStrategyConfig,
    ORBStrategyConfig,
    VWAPPullbackStrategyConfig,
)
from backend.core.models import (
    Bar,
    Exchange,
    RegimeType,
    Side,
    Signal,
    SignalAction,
    Tick,
)
from backend.engine.indicators import (
    adx_di,
    atr_wilder,
    compute_orb_levels,
    ema_series,
    rsi_wilder,
    supertrend,
    vwap_series_with_bands,
)
from backend.engine.regime import RegimeDetector
from backend.engine.ring_buffer import MultiTimeframeBarManager


class BaseStrategy(ABC):
    """Contract for all live & backtest intraday strategies."""

    strategy_id: str

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._last_signal_bar_idx: dict[str, int] = {}

    def reset_daily(self) -> None:
        self._last_signal_bar_idx.clear()

    @abstractmethod
    def on_bar(
        self,
        bar: Bar,
        bars_mgr: MultiTimeframeBarManager,
        regime_detector: RegimeDetector,
        clock: MarketClock,
        has_open_position: bool,
        exchange: Exchange,
    ) -> Signal | None:
        """Evaluate closed bar and return an actionable Signal or None."""

    def on_tick(
        self,
        tick: Tick,
        bars_mgr: MultiTimeframeBarManager,
        clock: MarketClock,
    ) -> Signal | None:
        """Optional sub-bar tick hook (default no-op)."""
        return None


class ORB_VWAP_Momentum(BaseStrategy):
    """Opening Range Breakout + VWAP + Supertrend + Volume Surge Momentum Strategy."""

    strategy_id = "orb_vwap_momentum"

    def __init__(self, config: ORBStrategyConfig | None = None) -> None:
        cfg = config or ORBStrategyConfig()
        super().__init__(enabled=cfg.enabled)
        self.cfg = cfg

    def on_bar(
        self,
        bar: Bar,
        bars_mgr: MultiTimeframeBarManager,
        regime_detector: RegimeDetector,
        clock: MarketClock,
        has_open_position: bool,
        exchange: Exchange,
    ) -> Signal | None:
        if not self.enabled or has_open_position:
            return None
        if bar.timeframe_sec != self.cfg.timeframe_sec:
            return None
        if not clock.can_open_new_positions(bar.open_ts_ns):
            return None

        buf = bars_mgr.get_buffer(bar.symbol, self.cfg.timeframe_sec)
        min_bars = max(5, (self.cfg.orb_minutes * 60) // self.cfg.timeframe_sec + 2)
        if buf is None or len(buf) < min_bars:
            return None

        arrays = buf.to_arrays()
        ts = arrays["timestamps_ns"]
        high = arrays["high"]
        low = arrays["low"]
        close = arrays["close"]
        volume = arrays["volume"]
        bar_idx = close.shape[0] - 1

        last_idx = self._last_signal_bar_idx.get(bar.symbol, -10_000)
        if (bar_idx - last_idx) < self.cfg.cooldown_bars:
            return None

        bar_dt = datetime.fromtimestamp(bar.open_ts_ns / 1_000_000_000, tz=IST)
        orb_start_dt = datetime.combine(bar_dt.date(), time(9, 15, 0), tzinfo=IST)
        orb_end_ns = int(orb_start_dt.timestamp() * 1_000_000_000) + (
            self.cfg.orb_minutes * 60 * 1_000_000_000
        )
        orb_start_ns = int(orb_start_dt.timestamp() * 1_000_000_000)

        orb_high, orb_low, orb_range, orb_done = compute_orb_levels(
            ts, high, low, orb_start_ns, orb_end_ns
        )
        if not orb_done or np.isnan(orb_high) or np.isnan(orb_low) or orb_low <= 0:
            return None

        orb_range_pct = (orb_range / orb_low) * 100.0
        if not (self.cfg.min_orb_range_pct <= orb_range_pct <= self.cfg.max_orb_range_pct):
            return None

        regime_snap = regime_detector.classify(high, low, close, volume)
        if close.shape[0] >= 30 and regime_snap.regime == RegimeType.CHOP_NO_TRADE:
            return None

        vwap, _, _, _, _, _ = vwap_series_with_bands(high, low, close, volume)
        ema_fast = ema_series(close, self.cfg.ema_fast)
        ema_slow = ema_series(close, self.cfg.ema_slow)
        atr_arr = atr_wilder(high, low, close, self.cfg.atr_period)
        st_dir, _, _, _ = supertrend(
            high, low, close, self.cfg.supertrend_period, self.cfg.supertrend_multiplier
        )
        adx_arr, _, _ = adx_di(high, low, close, self.cfg.adx_period)

        cur_close = float(close[-1])
        prev_close = float(close[-2])
        cur_vwap = float(vwap[-1])
        raw_atr = float(atr_arr[-1])
        # Fall back to mean true-range proxy during early intraday cold start before atr_period bars
        cur_atr = (
            raw_atr
            if not np.isnan(raw_atr)
            else float(np.mean(high[-min_bars:] - low[-min_bars:]))
        )
        cur_adx = float(adx_arr[-1]) if not np.isnan(adx_arr[-1]) else self.cfg.min_adx_trend
        if cur_atr <= 0.0 or cur_adx < self.cfg.min_adx_trend:
            return None

        avg_vol = float(np.mean(volume[-11:-1])) if volume.shape[0] >= 11 else float(np.mean(volume[:-1]))
        vol_ok = avg_vol <= 0 or float(volume[-1]) >= avg_vol * self.cfg.volume_surge_mult
        if not vol_ok:
            return None

        ema_bull = (
            True
            if (np.isnan(ema_fast[-1]) or np.isnan(ema_slow[-1]))
            else bool(ema_fast[-1] > ema_slow[-1])
        )
        ema_bear = (
            True
            if (np.isnan(ema_fast[-1]) or np.isnan(ema_slow[-1]))
            else bool(ema_fast[-1] < ema_slow[-1])
        )
        st_bull = True if st_dir[-1] == 0 else (st_dir[-1] == 1)
        st_bear = True if st_dir[-1] == 0 else (st_dir[-1] == -1)
        active_regime_bull = (
            regime_snap.regime in {RegimeType.TRENDING_UP, RegimeType.MEAN_REVERTING}
            if close.shape[0] >= 30
            else True
        )
        active_regime_bear = (
            regime_snap.regime in {RegimeType.TRENDING_DOWN, RegimeType.MEAN_REVERTING}
            if close.shape[0] >= 30
            else True
        )

        # Bullish ORB Breakout
        if (
            cur_close > orb_high
            and prev_close <= orb_high * 1.003
            and cur_close > cur_vwap
            and ema_bull
            and st_bull
            and active_regime_bull
        ):
            stop_loss = max(orb_low, cur_close - self.cfg.stop_atr_mult * cur_atr)
            risk_dist = max(cur_close - stop_loss, 0.5 * cur_atr)
            target = cur_close + self.cfg.target_r_mult * risk_dist
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_LONG,
                side=Side.BUY,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=regime_snap.regime,
                confidence=min(0.95, 0.60 + (cur_adx - self.cfg.min_adx_trend) / 40.0),
                reason=f"ORB_HIGH_BREAK({orb_high:.2f})>VWAP({cur_vwap:.2f}) ADX={cur_adx:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        # Bearish ORB Breakdown
        if (
            cur_close < orb_low
            and prev_close >= orb_low * 0.997
            and cur_close < cur_vwap
            and ema_bear
            and st_bear
            and active_regime_bear
        ):
            stop_loss = min(orb_high, cur_close + self.cfg.stop_atr_mult * cur_atr)
            risk_dist = max(stop_loss - cur_close, 0.5 * cur_atr)
            target = cur_close - self.cfg.target_r_mult * risk_dist
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_SHORT,
                side=Side.SELL,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=regime_snap.regime,
                confidence=min(0.95, 0.60 + (cur_adx - self.cfg.min_adx_trend) / 40.0),
                reason=f"ORB_LOW_BREAK({orb_low:.2f})<VWAP({cur_vwap:.2f}) ADX={cur_adx:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        return None


class VWAP_MeanReversion(BaseStrategy):
    """Fades extreme +/- 2 sigma VWAP deviations during non-trending regimes."""

    strategy_id = "vwap_mean_reversion"

    def __init__(self, config: MeanReversionStrategyConfig | None = None) -> None:
        cfg = config or MeanReversionStrategyConfig()
        super().__init__(enabled=cfg.enabled)
        self.cfg = cfg

    def on_bar(
        self,
        bar: Bar,
        bars_mgr: MultiTimeframeBarManager,
        regime_detector: RegimeDetector,
        clock: MarketClock,
        has_open_position: bool,
        exchange: Exchange,
    ) -> Signal | None:
        if not self.enabled or has_open_position:
            return None
        if bar.timeframe_sec != self.cfg.timeframe_sec:
            return None
        if not clock.can_open_new_positions(bar.open_ts_ns):
            return None

        buf = bars_mgr.get_buffer(bar.symbol, self.cfg.timeframe_sec)
        if buf is None or len(buf) < 30:
            return None

        arrays = buf.to_arrays()
        high = arrays["high"]
        low = arrays["low"]
        close = arrays["close"]
        volume = arrays["volume"]
        bar_idx = close.shape[0] - 1

        last_idx = self._last_signal_bar_idx.get(bar.symbol, -10_000)
        if (bar_idx - last_idx) < self.cfg.cooldown_bars:
            return None

        regime_snap = regime_detector.classify(high, low, close, volume)
        if regime_snap.regime != RegimeType.MEAN_REVERTING:
            return None
        if regime_snap.adx > self.cfg.max_adx_mean_revert:
            return None

        vwap, _, _, _, _, z_arr = vwap_series_with_bands(high, low, close, volume)
        rsi_arr = rsi_wilder(close, self.cfg.rsi_period)
        atr_arr = atr_wilder(high, low, close, self.cfg.atr_period)

        cur_close = float(close[-1])
        prev_close = float(close[-2])
        cur_vwap = float(vwap[-1])
        cur_z = float(z_arr[-1])
        cur_rsi = float(rsi_arr[-1])
        prev_rsi = float(rsi_arr[-2])
        cur_atr = float(atr_arr[-1])

        if np.isnan(cur_rsi) or np.isnan(prev_rsi) or np.isnan(cur_atr) or cur_atr <= 0:
            return None

        # Long mean-reversion bounce off lower -2 sigma VWAP band
        if (
            cur_z <= -self.cfg.vwap_z_entry
            and prev_rsi <= self.cfg.rsi_oversold
            and cur_rsi > prev_rsi
            and cur_close > prev_close
        ):
            stop_loss = cur_close - self.cfg.stop_atr_mult * cur_atr
            target = max(cur_vwap, cur_close + 1.5 * self.cfg.stop_atr_mult * cur_atr)
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_LONG,
                side=Side.BUY,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=regime_snap.regime,
                confidence=0.72,
                reason=f"VWAP_MR_LONG z={cur_z:.2f} RSI={cur_rsi:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        # Short mean-reversion fade off upper +2 sigma VWAP band
        if (
            cur_z >= self.cfg.vwap_z_entry
            and prev_rsi >= self.cfg.rsi_overbought
            and cur_rsi < prev_rsi
            and cur_close < prev_close
        ):
            stop_loss = cur_close + self.cfg.stop_atr_mult * cur_atr
            target = min(cur_vwap, cur_close - 1.5 * self.cfg.stop_atr_mult * cur_atr)
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_SHORT,
                side=Side.SELL,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=regime_snap.regime,
                confidence=0.72,
                reason=f"VWAP_MR_SHORT z={cur_z:.2f} RSI={cur_rsi:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        return None


class VWAP_Pullback(BaseStrategy):
    """Trend-aligned pullback to rising/falling VWAP on 1-minute bars."""

    strategy_id = "vwap_pullback"

    def __init__(self, config: VWAPPullbackStrategyConfig | None = None) -> None:
        cfg = config or VWAPPullbackStrategyConfig()
        super().__init__(enabled=cfg.enabled)
        self.cfg = cfg

    def on_bar(
        self,
        bar: Bar,
        bars_mgr: MultiTimeframeBarManager,
        regime_detector: RegimeDetector,
        clock: MarketClock,
        has_open_position: bool,
        exchange: Exchange,
    ) -> Signal | None:
        if not self.enabled or has_open_position:
            return None
        if bar.symbol in self.cfg.blocked_symbols:
            return None
        if bar.timeframe_sec != self.cfg.timeframe_sec:
            return None
        if not clock.can_open_new_positions(bar.open_ts_ns):
            return None

        buf = bars_mgr.get_buffer(bar.symbol, self.cfg.timeframe_sec)
        min_bars = max(30, self.cfg.ema_slow + 5, self.cfg.vwap_slope_bars + 5)
        if buf is None or len(buf) < min_bars:
            return None

        arrays = buf.to_arrays()
        high = arrays["high"]
        low = arrays["low"]
        close = arrays["close"]
        volume = arrays["volume"]
        bar_idx = close.shape[0] - 1

        last_idx = self._last_signal_bar_idx.get(bar.symbol, -10_000)
        if (bar_idx - last_idx) < self.cfg.cooldown_bars:
            return None

        regime_snap = regime_detector.classify(high, low, close, volume)
        if regime_snap.adx < self.cfg.min_adx_trend:
            return None

        vwap, _, _, _, _, _ = vwap_series_with_bands(high, low, close, volume)
        ema_fast = ema_series(close, self.cfg.ema_fast)
        ema_slow = ema_series(close, self.cfg.ema_slow)
        atr_arr = atr_wilder(high, low, close, self.cfg.atr_period)
        adx_arr, pdi_arr, mdi_arr = adx_di(high, low, close, self.cfg.adx_period)

        cur_close = float(close[-1])
        prev_close = float(close[-2])
        cur_low = float(low[-1])
        cur_high = float(high[-1])
        cur_vwap = float(vwap[-1])
        slope_ref_vwap = float(vwap[-1 - self.cfg.vwap_slope_bars])
        cur_atr = float(atr_arr[-1])
        cur_adx = float(adx_arr[-1]) if not np.isnan(adx_arr[-1]) else 0.0
        cur_pdi = float(pdi_arr[-1]) if not np.isnan(pdi_arr[-1]) else 0.0
        cur_mdi = float(mdi_arr[-1]) if not np.isnan(mdi_arr[-1]) else 0.0

        if (
            cur_vwap <= 0
            or np.isnan(cur_atr)
            or cur_atr <= 0
            or np.isnan(ema_fast[-1])
            or np.isnan(ema_slow[-1])
            or cur_adx < self.cfg.min_adx_trend
        ):
            return None

        avg_vol = float(np.mean(volume[-21:-1])) if volume.shape[0] >= 21 else float(np.mean(volume[:-1]))
        if avg_vol > 0 and float(volume[-1]) < avg_vol * self.cfg.min_rel_volume:
            return None

        band = self.cfg.vwap_pullback_band_pct / 100.0
        vwap_rising = cur_vwap > slope_ref_vwap
        vwap_falling = cur_vwap < slope_ref_vwap

        # Bullish VWAP Pullback: rising VWAP + uptrend + dipped into VWAP band + bullish close above VWAP
        if (
            cur_pdi > cur_mdi
            and vwap_rising
            and ema_fast[-1] > ema_slow[-1]
            and (cur_low <= cur_vwap * (1.0 + band) or float(low[-2]) <= cur_vwap * (1.0 + band))
            and cur_low >= cur_vwap * (1.0 - band * 2.0)
            and cur_close > cur_vwap
            and cur_close > bar.open
            and cur_close > prev_close
        ):
            stop_loss = min(cur_low - 0.5 * cur_atr, cur_close - self.cfg.stop_atr_mult * cur_atr)
            risk_dist = max(cur_close - stop_loss, 0.5 * cur_atr)
            target = cur_close + self.cfg.target_r_mult * risk_dist
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_LONG,
                side=Side.BUY,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=RegimeType.TRENDING_UP,
                confidence=min(0.92, 0.62 + (cur_adx - self.cfg.min_adx_trend) / 40.0),
                reason=f"VWAP_PB_LONG px={cur_close:.2f}>VWAP={cur_vwap:.2f} ADX={cur_adx:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        # Bearish VWAP Pullback: falling VWAP + downtrend + bounced into VWAP band + bearish close below VWAP
        if (
            cur_mdi > cur_pdi
            and vwap_falling
            and ema_fast[-1] < ema_slow[-1]
            and (cur_high >= cur_vwap * (1.0 - band) or float(high[-2]) >= cur_vwap * (1.0 - band))
            and cur_high <= cur_vwap * (1.0 + band * 2.0)
            and cur_close < cur_vwap
            and cur_close < bar.open
            and cur_close < prev_close
        ):
            stop_loss = max(cur_high + 0.5 * cur_atr, cur_close + self.cfg.stop_atr_mult * cur_atr)
            risk_dist = max(stop_loss - cur_close, 0.5 * cur_atr)
            target = cur_close - self.cfg.target_r_mult * risk_dist
            self._last_signal_bar_idx[bar.symbol] = bar_idx
            return Signal(
                signal_id=f"sig_{uuid.uuid4().hex[:12]}",
                strategy_id=self.strategy_id,
                symbol=bar.symbol,
                token=bar.token,
                exchange=exchange,
                action=SignalAction.ENTER_SHORT,
                side=Side.SELL,
                reference_price=cur_close,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                atr=cur_atr,
                regime=RegimeType.TRENDING_DOWN,
                confidence=min(0.92, 0.62 + (cur_adx - self.cfg.min_adx_trend) / 40.0),
                reason=f"VWAP_PB_SHORT px={cur_close:.2f}<VWAP={cur_vwap:.2f} ADX={cur_adx:.1f}",
                ts_ns=bar.open_ts_ns,
            )

        return None
