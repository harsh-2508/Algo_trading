export interface PnLSummary {
  capital: number;
  realized_gross: number;
  charges: number;
  realized_net: number;
  unrealized: number;
  total_net: number;
  trade_count: number;
  win_count: number;
}

export interface StrategyState {
  strategy_id: string;
  enabled: boolean;
}

export interface TickSnapshot {
  ltp: number;
  bid: number;
  ask: number;
  volume: number;
  regime: string;
}

export interface PositionRow {
  symbol: string;
  side: "BUY" | "SELL";
  quantity: number;
  avg_entry_price: number;
  ltp: number;
  unrealized_pnl: number;
  stop_loss: number;
  target: number;
  breakeven_armed: boolean;
  trailing_active: boolean;
  strategy_id: string;
}

export interface OrderRow {
  client_order_id: string;
  broker_order_id: string | null;
  symbol: string;
  side: "BUY" | "SELL";
  order_type: string;
  quantity: number;
  price: number;
  status: string;
  filled_qty: number;
  avg_fill_price: number;
  strategy_id: string;
  rejection_reason: string;
  last_update_ns: number;
}

export interface SignalRow {
  signal_id: string;
  strategy_id: string;
  symbol: string;
  action: string;
  price: number;
  stop_loss: number;
  target: number;
  regime: string;
  reason: string;
  ts_ns: number;
}

export interface LatencyStats {
  count: number;
  p50_us: number;
  p95_us: number;
  p99_us: number;
  max_us: number;
  mean_us: number;
}

export interface TelemetryState {
  ts_ist: string;
  mode: string;
  market_phase: string;
  verified_ip: string;
  kill_switch: {
    active: boolean;
    reason: string;
  };
  pnl: PnLSummary;
  strategies: StrategyState[];
  ticks: Record<string, TickSnapshot>;
  positions: PositionRow[];
  orders: OrderRow[];
  signals: SignalRow[];
  latency: Record<string, LatencyStats>;
  reconciler_ok: boolean;
}

export interface BarPoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  vwap: number;
}
