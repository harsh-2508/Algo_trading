from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from backend.core.config import RegimeDetectorConfig
from backend.core.models import RegimeType
from backend.engine.indicators import (
    adx_di,
    atr_wilder,
    ema_series,
    vwap_series_with_bands,
)


@dataclass(frozen=True, slots=True)
class RegimeSnapshot:
    regime: RegimeType
    adx: float
    plus_di: float
    minus_di: float
    ema_slope_pct: float
    atr_pct: float
    vwap_z: float


class RegimeDetector:
    """Classifies intraday symbol regime into Trending, Mean-Reverting, or Chop."""

    def __init__(self, config: RegimeDetectorConfig | None = None) -> None:
        self._cfg = config or RegimeDetectorConfig()

    def classify(
        self,
        high: NDArray[np.float64],
        low: NDArray[np.float64],
        close: NDArray[np.float64],
        volume: NDArray[np.float64],
    ) -> RegimeSnapshot:
        n = close.shape[0]
        if n < 30:
            return RegimeSnapshot(
                regime=RegimeType.CHOP_NO_TRADE,
                adx=0.0,
                plus_di=0.0,
                minus_di=0.0,
                ema_slope_pct=0.0,
                atr_pct=0.0,
                vwap_z=0.0,
            )

        adx_arr, pdi_arr, mdi_arr = adx_di(high, low, close, period=14)
        ema_fast = ema_series(close, 9)
        ema_slow = ema_series(close, 21)
        atr_arr = atr_wilder(high, low, close, period=14)
        _, _, _, _, _, z_arr = vwap_series_with_bands(high, low, close, volume)

        cur_adx = float(adx_arr[-1]) if not np.isnan(adx_arr[-1]) else 0.0
        cur_pdi = float(pdi_arr[-1]) if not np.isnan(pdi_arr[-1]) else 0.0
        cur_mdi = float(mdi_arr[-1]) if not np.isnan(mdi_arr[-1]) else 0.0
        cur_atr = float(atr_arr[-1]) if not np.isnan(atr_arr[-1]) else 0.0
        cur_close = float(close[-1])
        cur_z = float(z_arr[-1]) if not np.isnan(z_arr[-1]) else 0.0

        ema_slope_pct = 0.0
        if not np.isnan(ema_fast[-1]) and not np.isnan(ema_fast[-4]) and ema_fast[-4] > 0:
            ema_slope_pct = ((ema_fast[-1] - ema_fast[-4]) / ema_fast[-4]) * 100.0

        atr_pct = (cur_atr / cur_close) * 100.0 if cur_close > 0 else 0.0

        # Volatility squeeze / ultra-low ADX chop filter
        valid_atr = atr_arr[~np.isnan(atr_arr)]
        atr_ratio = (
            (cur_atr / float(np.mean(valid_atr[-20:])))
            if valid_atr.size >= 5 and np.mean(valid_atr[-20:]) > 0
            else 1.0
        )

        if cur_adx < self._cfg.adx_chop_floor or atr_ratio < self._cfg.bb_squeeze_atr_ratio:
            regime = RegimeType.CHOP_NO_TRADE
        elif cur_adx >= self._cfg.adx_trend_threshold:
            if (
                cur_pdi > cur_mdi
                and ema_fast[-1] >= ema_slow[-1]
                and ema_slope_pct >= self._cfg.ema_slope_threshold_pct
            ):
                regime = RegimeType.TRENDING_UP
            elif (
                cur_mdi > cur_pdi
                and ema_fast[-1] <= ema_slow[-1]
                and ema_slope_pct <= -self._cfg.ema_slope_threshold_pct
            ):
                regime = RegimeType.TRENDING_DOWN
            else:
                regime = RegimeType.CHOP_NO_TRADE
        else:
            regime = RegimeType.MEAN_REVERTING

        return RegimeSnapshot(
            regime=regime,
            adx=cur_adx,
            plus_di=cur_pdi,
            minus_di=cur_mdi,
            ema_slope_pct=ema_slope_pct,
            atr_pct=atr_pct,
            vwap_z=cur_z,
        )
