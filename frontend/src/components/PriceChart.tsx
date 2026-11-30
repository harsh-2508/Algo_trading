import { useEffect, useRef } from "react";
import {
  ColorType,
  createChart,
  IChartApi,
  ISeriesApi,
  UTCTimestamp,
} from "lightweight-charts";
import type { BarPoint } from "../types";

interface PriceChartProps {
  symbol: string;
  bars: BarPoint[];
}

export function PriceChart({ symbol, bars }: PriceChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const vwapSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#090d16" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "#1e293b" },
        horzLines: { color: "#1e293b" },
      },
      width: el.clientWidth,
      height: 360,
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        borderColor: "#1e293b",
      },
      rightPriceScale: {
        borderColor: "#1e293b",
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    const vwapSeries = chart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 2,
      title: "VWAP",
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    vwapSeriesRef.current = vwapSeries;

    const observer = new ResizeObserver(() => {
      if (containerRef.current && chartRef.current) {
        chartRef.current.applyOptions({
          width: containerRef.current.clientWidth,
        });
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!candleSeriesRef.current || !vwapSeriesRef.current) return;
    if (bars.length === 0) {
      candleSeriesRef.current.setData([]);
      vwapSeriesRef.current.setData([]);
      return;
    }

    const candles = bars.map((b) => ({
      time: b.time as UTCTimestamp,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }));

    const vwapLine = bars.map((b) => ({
      time: b.time as UTCTimestamp,
      value: b.vwap,
    }));

    candleSeriesRef.current.setData(candles);
    vwapSeriesRef.current.setData(vwapLine);
    chartRef.current?.timeScale().fitContent();
  }, [bars, symbol]);

  return (
    <div className="rounded-xl border border-slate-800 bg-[#090d16] p-3">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span className="font-semibold text-slate-200">{symbol} — OHLC + Intraday VWAP</span>
        <span className="flex items-center gap-3">
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400" /> VWAP
          </span>
          <span>NSE IST</span>
        </span>
      </div>
      <div ref={containerRef} className="w-full" />
    </div>
  );
}
