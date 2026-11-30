import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertOctagon,
  Cpu,
  Power,
  ShieldCheck,
  TrendingUp,
  Zap,
} from "lucide-react";
import { PriceChart } from "./components/PriceChart";
import type { BarPoint, TelemetryState } from "./types";

const formatINR = (val: number): string =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(val);

export function App() {
  const [state, setState] = useState<TelemetryState | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [selectedSymbol, setSelectedSymbol] = useState("RELIANCE");
  const [timeframeSec, setTimeframeSec] = useState(300);
  const [bars, setBars] = useState<BarPoint[]>([]);
  const [busyAction, setBusyAction] = useState(false);

  // Live WebSocket telemetry stream
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;

    const connect = () => {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const wsUrl = `${proto}://${window.location.host}/ws/telemetry`;
      ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        reconnectTimer = window.setTimeout(connect, 1500);
      };
      ws.onmessage = (evt) => {
        try {
          const text =
            evt.data instanceof ArrayBuffer
              ? new TextDecoder().decode(evt.data)
              : String(evt.data);
          const parsed: TelemetryState = JSON.parse(text);
          setState(parsed);
        } catch {
          // ignore malformed packet
        }
      };
    };

    connect();
    return () => {
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  // Poll bars for selected symbol & timeframe
  useEffect(() => {
    let active = true;
    const fetchBars = async () => {
      try {
        const res = await fetch(
          `/api/bars/${encodeURIComponent(selectedSymbol)}?timeframe_sec=${timeframeSec}`
        );
        if (res.ok && active) {
          const data: BarPoint[] = await res.json();
          setBars(data);
        }
      } catch {
        // ignore transient network errors
      }
    };

    fetchBars();
    const timer = window.setInterval(fetchBars, 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [selectedSymbol, timeframeSec]);

  const toggleKillSwitch = useCallback(async () => {
    if (!state) return;
    setBusyAction(true);
    try {
      await fetch("/api/kill-switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          active: !state.kill_switch.active,
          reason: !state.kill_switch.active
            ? "OPERATOR_UI_EMERGENCY_HALT"
            : "OPERATOR_UI_RESET",
        }),
      });
    } finally {
      setBusyAction(false);
    }
  }, [state]);

  const triggerSquareOff = useCallback(async () => {
    setBusyAction(true);
    try {
      await fetch("/api/square-off", { method: "POST" });
    } finally {
      setBusyAction(false);
    }
  }, []);

  const toggleStrategy = useCallback(
    async (strategyId: string, enabled: boolean) => {
      await fetch(`/api/strategies/${encodeURIComponent(strategyId)}/toggle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      });
    },
    []
  );

  const symbols = useMemo(() => {
    const keys = state ? Object.keys(state.ticks) : [];
    return keys.length > 0
      ? keys
      : ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN"];
  }, [state]);

  const decisionLat = state?.latency["tick_to_decision_us"];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 px-4 py-3 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400">
              <Zap className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-wide text-white uppercase">
                  Kotak Neo ULL Algo Terminal
                </h1>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-amber-300 uppercase">
                  {state?.mode ?? "CONNECTING"}
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-sky-300">
                  {state?.market_phase ?? "—"}
                </span>
              </div>
              <p className="text-xs text-slate-400 tabular-nums">
                ap-south-1 Static IP: <span className="text-slate-200">{state?.verified_ip || "—"}</span>
                {" · "}SEBI 8 OPS Cap{" · "}15:12 IST Square-Off
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span
              className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
                wsConnected
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-rose-500/15 text-rose-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  wsConnected ? "bg-emerald-400 animate-pulse" : "bg-rose-400"
                }`}
              />
              {wsConnected ? "LIVE STREAM" : "RECONNECTING"}
            </span>

            <button
              onClick={triggerSquareOff}
              disabled={busyAction}
              className="rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-300 transition hover:bg-amber-500/25 disabled:opacity-50"
            >
              Square Off All
            </button>

            <button
              onClick={toggleKillSwitch}
              disabled={busyAction}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition disabled:opacity-50 ${
                state?.kill_switch.active
                  ? "bg-emerald-600 text-white hover:bg-emerald-500"
                  : "bg-rose-600 text-white hover:bg-rose-500"
              }`}
            >
              <AlertOctagon className="h-3.5 w-3.5" />
              {state?.kill_switch.active ? "RESET KILL SWITCH" : "KILL SWITCH"}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1600px] space-y-4 p-4">
        {/* Kill Switch Banner */}
        {state?.kill_switch.active && (
          <div className="flex items-center justify-between rounded-xl border border-rose-500/50 bg-rose-950/50 px-4 py-2.5 text-sm text-rose-200">
            <span className="font-semibold">
              KILL SWITCH ENGAGED: {state.kill_switch.reason}
            </span>
            <span className="text-xs text-rose-300">All new entries halted</span>
          </div>
        )}

        {/* Top KPI Cards */}
        <section className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="text-xs text-slate-400">Net P&amp;L (After Charges)</div>
            <div
              className={`mt-1 text-xl font-bold tabular-nums ${
                (state?.pnl.total_net ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              {formatINR(state?.pnl.total_net ?? 0)}
            </div>
            <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
              Unrealized: {formatINR(state?.pnl.unrealized ?? 0)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="text-xs text-slate-400">Gross / Indian Charges</div>
            <div className="mt-1 text-xl font-bold text-slate-100 tabular-nums">
              {formatINR(state?.pnl.realized_gross ?? 0)}
            </div>
            <div className="mt-1 text-[11px] text-amber-400 tabular-nums">
              STT+GST+Stamp: {formatINR(state?.pnl.charges ?? 0)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="text-xs text-slate-400">Trades / Win Rate</div>
            <div className="mt-1 text-xl font-bold text-slate-100 tabular-nums">
              {state?.pnl.trade_count ?? 0} trades
            </div>
            <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
              Wins: {state?.pnl.win_count ?? 0} (
              {state && state.pnl.trade_count > 0
                ? ((state.pnl.win_count / state.pnl.trade_count) * 100).toFixed(1)
                : "0.0"}
              %)
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Cpu className="h-3.5 w-3.5" /> Tick-to-Decision Latency
            </div>
            <div className="mt-1 text-xl font-bold text-sky-400 tabular-nums">
              {decisionLat ? `${decisionLat.p50_us.toFixed(0)} µs` : "—"}
            </div>
            <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
              p95: {decisionLat ? `${decisionLat.p95_us.toFixed(0)} µs` : "—"} · p99:{" "}
              {decisionLat ? `${decisionLat.p99_us.toFixed(0)} µs` : "—"}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <ShieldCheck className="h-3.5 w-3.5" /> Reconciler &amp; Guardrails
            </div>
            <div className="mt-1 text-xl font-bold text-emerald-400">
              {state?.reconciler_ok ?? true ? "SYNCED" : "DRIFT ALERT"}
            </div>
            <div className="mt-1 text-[11px] text-slate-400">
              MPP Limit Active · 5s Audit
            </div>
          </div>
        </section>

        {/* Chart + Watchlist + Strategies */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {symbols.map((sym) => (
                  <button
                    key={sym}
                    onClick={() => setSelectedSymbol(sym)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      selectedSymbol === sym
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50"
                        : "bg-slate-900 text-slate-400 hover:bg-slate-800"
                    }`}
                  >
                    {sym}
                  </button>
                ))}
              </div>
              <div className="flex gap-1 rounded-lg bg-slate-900 p-1 text-xs">
                {[
                  { label: "1m", sec: 60 },
                  { label: "3m", sec: 180 },
                  { label: "5m", sec: 300 },
                  { label: "15m", sec: 900 },
                ].map((tf) => (
                  <button
                    key={tf.sec}
                    onClick={() => setTimeframeSec(tf.sec)}
                    className={`rounded px-2.5 py-1 font-medium ${
                      timeframeSec === tf.sec
                        ? "bg-slate-700 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {tf.label}
                  </button>
                ))}
              </div>
            </div>
            <PriceChart symbol={selectedSymbol} bars={bars} />
          </div>

          <div className="space-y-4 lg:col-span-4">
            {/* Strategy Controls */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Activity className="h-4 w-4 text-emerald-400" /> Active Strategies
              </div>
              <div className="space-y-2">
                {(state?.strategies ?? []).map((strat) => (
                  <div
                    key={strat.strategy_id}
                    className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2"
                  >
                    <span className="text-xs font-mono text-slate-200">
                      {strat.strategy_id}
                    </span>
                    <button
                      onClick={() =>
                        toggleStrategy(strat.strategy_id, !strat.enabled)
                      }
                      className={`flex items-center gap-1 rounded px-2.5 py-1 text-[11px] font-semibold ${
                        strat.enabled
                          ? "bg-emerald-500/20 text-emerald-300"
                          : "bg-slate-800 text-slate-400"
                      }`}
                    >
                      <Power className="h-3 w-3" />
                      {strat.enabled ? "ON" : "OFF"}
                    </button>
                  </div>
                ))}
              </div>
            </div>

            {/* Live Market Regime Watchlist */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <TrendingUp className="h-4 w-4 text-sky-400" /> Live L1 &amp; Regime
              </div>
              <div className="divide-y divide-slate-800/80">
                {Object.entries(state?.ticks ?? {}).map(([sym, t]) => (
                  <div
                    key={sym}
                    onClick={() => setSelectedSymbol(sym)}
                    className="flex cursor-pointer items-center justify-between py-2 text-xs hover:bg-slate-800/30"
                  >
                    <div>
                      <div className="font-semibold text-slate-200">{sym}</div>
                      <div className="text-[10px] text-slate-400">{t.regime}</div>
                    </div>
                    <div className="text-right tabular-nums">
                      <div className="font-bold text-white">₹{t.ltp.toFixed(2)}</div>
                      <div className="text-[10px] text-slate-400">
                        {t.bid.toFixed(2)} / {t.ask.toFixed(2)}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Positions & Order Audit Blotter */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Open Positions */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
              Open MIS Positions ({state?.positions.length ?? 0})
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2">Symbol</th>
                    <th className="py-2">Side</th>
                    <th className="py-2 text-right">Qty</th>
                    <th className="py-2 text-right">Entry</th>
                    <th className="py-2 text-right">LTP</th>
                    <th className="py-2 text-right">SL / BE</th>
                    <th className="py-2 text-right">MTM</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 tabular-nums">
                  {(state?.positions ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-6 text-center text-slate-500">
                        No open positions
                      </td>
                    </tr>
                  ) : (
                    state?.positions.map((p) => (
                      <tr key={p.symbol}>
                        <td className="py-2 font-semibold text-white">{p.symbol}</td>
                        <td
                          className={`py-2 font-semibold ${
                            p.side === "BUY" ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {p.side}
                        </td>
                        <td className="py-2 text-right">{p.quantity}</td>
                        <td className="py-2 text-right">₹{p.avg_entry_price.toFixed(2)}</td>
                        <td className="py-2 text-right">₹{p.ltp.toFixed(2)}</td>
                        <td className="py-2 text-right">
                          ₹{p.stop_loss.toFixed(2)}
                          {p.breakeven_armed && (
                            <span className="ml-1 rounded bg-emerald-500/20 px-1 text-[10px] text-emerald-300">
                              1R
                            </span>
                          )}
                        </td>
                        <td
                          className={`py-2 text-right font-semibold ${
                            p.unrealized_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {formatINR(p.unrealized_pnl)}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* SEBI Order Audit Blotter */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
              Order FSM &amp; SEBI Audit Blotter ({state?.orders.length ?? 0})
            </h2>
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-2">Symbol</th>
                    <th className="py-2">Side</th>
                    <th className="py-2">Type</th>
                    <th className="py-2 text-right">Qty</th>
                    <th className="py-2 text-right">Limit Px</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 tabular-nums">
                  {(state?.orders ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-6 text-center text-slate-500">
                        No orders dispatched yet
                      </td>
                    </tr>
                  ) : (
                    state?.orders.slice(0, 20).map((o) => (
                      <tr key={o.client_order_id}>
                        <td className="py-2 font-semibold text-white">{o.symbol}</td>
                        <td
                          className={`py-2 font-semibold ${
                            o.side === "BUY" ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {o.side}
                        </td>
                        <td className="py-2 text-slate-300">{o.order_type}</td>
                        <td className="py-2 text-right">{o.quantity}</td>
                        <td className="py-2 text-right">₹{o.price.toFixed(2)}</td>
                        <td className="py-2">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              o.status === "FILLED"
                                ? "bg-emerald-500/20 text-emerald-300"
                                : o.status.includes("REJECTED")
                                ? "bg-rose-500/20 text-rose-300"
                                : "bg-sky-500/20 text-sky-300"
                            }`}
                          >
                            {o.status}
                          </span>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
