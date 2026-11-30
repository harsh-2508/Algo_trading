-- =============================================================================
-- TimescaleDB + PostgreSQL 16 Schema for Kotak Neo Algo Trading Platform
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Raw Market Ticks Hypertable
CREATE TABLE IF NOT EXISTS market_ticks (
    time            TIMESTAMPTZ      NOT NULL,
    symbol          TEXT             NOT NULL,
    token           TEXT             NOT NULL,
    exchange        TEXT             NOT NULL,
    ltp             DOUBLE PRECISION NOT NULL,
    ltq             BIGINT           NOT NULL DEFAULT 0,
    volume          BIGINT           NOT NULL DEFAULT 0,
    oi              BIGINT           NOT NULL DEFAULT 0,
    bid             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ask             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    atp             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    recv_ts_ns      BIGINT           NOT NULL
);

SELECT create_hypertable('market_ticks', 'time', if_not_exists => TRUE, chunk_time_interval => INTERVAL '1 day');
CREATE INDEX IF NOT EXISTS idx_market_ticks_sym_time ON market_ticks (symbol, time DESC);

-- 2. Multi-Timeframe OHLCV Bars Hypertable
CREATE TABLE IF NOT EXISTS ohlcv_bars (
    time            TIMESTAMPTZ      NOT NULL,
    symbol          TEXT             NOT NULL,
    token           TEXT             NOT NULL,
    timeframe_sec   INTEGER          NOT NULL,
    open            DOUBLE PRECISION NOT NULL,
    high            DOUBLE PRECISION NOT NULL,
    low             DOUBLE PRECISION NOT NULL,
    close           DOUBLE PRECISION NOT NULL,
    volume          BIGINT           NOT NULL,
    vwap            DOUBLE PRECISION NOT NULL,
    tick_count      INTEGER          NOT NULL DEFAULT 0,
    PRIMARY KEY (time, symbol, timeframe_sec)
);

SELECT create_hypertable('ohlcv_bars', 'time', if_not_exists => TRUE, chunk_time_interval => INTERVAL '7 days');
CREATE INDEX IF NOT EXISTS idx_ohlcv_bars_sym_tf_time ON ohlcv_bars (symbol, timeframe_sec, time DESC);

-- 3. Immutable SEBI Algo Order Audit Log (5+ year compliance retention)
CREATE TABLE IF NOT EXISTS sebi_order_audit (
    event_time          TIMESTAMPTZ      NOT NULL,
    client_order_id     TEXT             NOT NULL,
    parent_order_id     TEXT,
    broker_order_id     TEXT,
    strategy_id         TEXT             NOT NULL,
    algo_tag            TEXT             NOT NULL,
    source_ip           TEXT             NOT NULL,
    symbol              TEXT             NOT NULL,
    token               TEXT             NOT NULL,
    exchange            TEXT             NOT NULL,
    side                TEXT             NOT NULL,
    product             TEXT             NOT NULL,
    order_type          TEXT             NOT NULL,
    requested_qty       INTEGER          NOT NULL,
    limit_price         DOUBLE PRECISION NOT NULL,
    trigger_price       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mpp_reference_ltp   DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status              TEXT             NOT NULL,
    filled_qty          INTEGER          NOT NULL DEFAULT 0,
    avg_fill_price      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rejection_reason    TEXT,
    risk_snapshot       JSONB            NOT NULL DEFAULT '{}'::jsonb
);

SELECT create_hypertable('sebi_order_audit', 'event_time', if_not_exists => TRUE, chunk_time_interval => INTERVAL '30 days');
CREATE INDEX IF NOT EXISTS idx_sebi_audit_coid ON sebi_order_audit (client_order_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_sebi_audit_boid ON sebi_order_audit (broker_order_id, event_time DESC);

-- 4. Completed Round-Trip Trade Executions & Exact Indian Statutory Charges
CREATE TABLE IF NOT EXISTS trade_executions (
    trade_id            TEXT             PRIMARY KEY,
    entry_time          TIMESTAMPTZ      NOT NULL,
    exit_time           TIMESTAMPTZ      NOT NULL,
    strategy_id         TEXT             NOT NULL,
    symbol              TEXT             NOT NULL,
    exchange            TEXT             NOT NULL,
    side                TEXT             NOT NULL,
    quantity            INTEGER          NOT NULL,
    entry_price         DOUBLE PRECISION NOT NULL,
    exit_price          DOUBLE PRECISION NOT NULL,
    gross_pnl           DOUBLE PRECISION NOT NULL,
    total_charges       DOUBLE PRECISION NOT NULL,
    net_pnl             DOUBLE PRECISION NOT NULL,
    charge_breakdown    JSONB            NOT NULL,
    exit_reason         TEXT             NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trades_exit_time ON trade_executions (exit_time DESC);

-- 5. Microsecond Hot-Path Latency Telemetry
CREATE TABLE IF NOT EXISTS latency_telemetry (
    time                TIMESTAMPTZ      NOT NULL,
    stage               TEXT             NOT NULL,
    trace_id            TEXT             NOT NULL,
    duration_us         DOUBLE PRECISION NOT NULL,
    symbol              TEXT
);

SELECT create_hypertable('latency_telemetry', 'time', if_not_exists => TRUE, chunk_time_interval => INTERVAL '1 day');
CREATE INDEX IF NOT EXISTS idx_latency_stage_time ON latency_telemetry (stage, time DESC);

-- 6. Daily P&L & Risk Summary
CREATE TABLE IF NOT EXISTS daily_pnl_summary (
    trade_date          DATE             PRIMARY KEY,
    starting_capital    DOUBLE PRECISION NOT NULL,
    realized_gross_pnl  DOUBLE PRECISION NOT NULL,
    total_charges       DOUBLE PRECISION NOT NULL,
    net_pnl             DOUBLE PRECISION NOT NULL,
    max_drawdown_inr    DOUBLE PRECISION NOT NULL,
    win_count           INTEGER          NOT NULL,
    loss_count          INTEGER          NOT NULL,
    total_orders        INTEGER          NOT NULL,
    kill_switch_fired   BOOLEAN          NOT NULL DEFAULT FALSE,
    updated_at          TIMESTAMPTZ      NOT NULL DEFAULT NOW()
);

-- Compression policies for TimescaleDB storage efficiency
ALTER TABLE market_ticks SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'symbol'
);
SELECT add_compression_policy('market_ticks', INTERVAL '3 days', if_not_exists => TRUE);

ALTER TABLE latency_telemetry SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'stage'
);
SELECT add_compression_policy('latency_telemetry', INTERVAL '7 days', if_not_exists => TRUE);
