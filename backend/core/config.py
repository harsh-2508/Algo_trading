from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ScheduleConfig(BaseModel):
    bootstrap_time_ist: str = "08:45:00"
    market_open_ist: str = "09:15:00"
    orb_end_ist: str = "09:30:00"
    new_entry_cutoff_ist: str = "15:05:00"
    auto_square_off_ist: str = "15:12:00"
    market_close_ist: str = "15:30:00"
    eod_report_ist: str = "15:35:00"
    nse_holidays_2026: list[str] = Field(default_factory=list)


class BrokerConfig(BaseModel):
    ip_check_urls: list[str] = Field(
        default_factory=lambda: [
            "https://checkip.amazonaws.com",
            "https://api.ipify.org",
        ]
    )
    ip_check_timeout_sec: float = 3.0
    scrip_master_refresh_hour_ist: int = 8
    stale_tick_threshold_ms: int = 5000
    ws_reconnect_backoff_ms: int = 500
    ws_max_reconnect_attempts: int = 50
    reconcile_interval_sec: float = 5.0
    default_product: str = "MIS"


class RiskConfig(BaseModel):
    total_capital_inr: float = 500000.0
    enforce_notional_ledger: bool = False
    max_deployed_notional_inr: float = 10000.0
    risk_per_trade_inr: float = 0.0
    risk_per_trade_pct: float = 0.75
    max_daily_drawdown_pct: float = 2.50
    max_daily_loss_inr: float = 12500.0
    max_open_positions: int = 5
    max_position_notional_inr: float = 250000.0
    max_portfolio_exposure_inr: float = 1000000.0
    max_trades_per_day: int = 0
    max_consecutive_losses: int = 0
    consecutive_loss_cooldown_sec: int = 2700
    circuit_band_buffer_pct: float = 1.0
    allow_options_trading: bool = True
    max_orders_per_second: float = 8.0
    mpp_buffer_pct: float = 0.20
    max_spread_bps: float = 25.0
    fat_finger_deviation_pct: float = 5.0
    min_atr_stop_pct: float = 0.25
    max_atr_stop_pct: float = 3.00


class ExecutionConfig(BaseModel):
    default_tick_size: float = 0.05
    iceberg_slice_delay_ms: int = 150
    order_ack_timeout_ms: int = 3000
    breakeven_trigger_r: float = 1.0
    breakeven_buffer_pct: float = 0.05
    trailing_atr_multiplier: float = 1.5
    place_broker_sl_order: bool = True
    sl_limit_slippage_pct: float = 0.25


class StorageConfig(BaseModel):
    ring_buffer_capacity: int = 512
    tsdb_batch_size: int = 500
    tsdb_flush_interval_ms: int = 250
    redis_tick_ttl_sec: int = 300


class SymbolConfig(BaseModel):
    symbol: str
    exchange: str = "NSE_CM"
    trading_symbol: str
    lot_size: int = 1
    tick_size: float = 0.05
    freeze_qty: int = 100000
    token: str = ""


class ORBStrategyConfig(BaseModel):
    enabled: bool = True
    timeframe_sec: int = 300
    orb_minutes: int = 15
    ema_fast: int = 9
    ema_slow: int = 21
    atr_period: int = 14
    supertrend_period: int = 10
    supertrend_multiplier: float = 3.0
    adx_period: int = 14
    min_adx_trend: float = 20.0
    volume_surge_mult: float = 1.30
    stop_atr_mult: float = 1.50
    target_r_mult: float = 2.50
    min_orb_range_pct: float = 0.25
    max_orb_range_pct: float = 2.20
    cooldown_bars: int = 3


class MeanReversionStrategyConfig(BaseModel):
    enabled: bool = True
    timeframe_sec: int = 180
    vwap_z_entry: float = 2.0
    rsi_period: int = 14
    rsi_overbought: float = 72.0
    rsi_oversold: float = 28.0
    adx_period: int = 14
    max_adx_mean_revert: float = 22.0
    atr_period: int = 14
    stop_atr_mult: float = 1.25
    cooldown_bars: int = 4


class VWAPPullbackStrategyConfig(BaseModel):
    enabled: bool = True
    timeframe_sec: int = 60  # 1-minute intraday pullback execution
    ema_fast: int = 9
    ema_slow: int = 21
    adx_period: int = 14
    min_adx_trend: float = 18.0
    vwap_pullback_band_pct: float = 0.25
    vwap_slope_bars: int = 5
    atr_period: int = 14
    stop_atr_mult: float = 1.25
    target_r_mult: float = 2.00
    cooldown_bars: int = 5
    min_rel_volume: float = 0.90
    blocked_symbols: list[str] = Field(default_factory=list)


class RegimeDetectorConfig(BaseModel):
    adx_trend_threshold: float = 23.0
    adx_chop_floor: float = 14.0
    ema_slope_threshold_pct: float = 0.04
    bb_squeeze_atr_ratio: float = 0.65


class StrategiesBundle(BaseModel):
    orb_vwap_momentum: ORBStrategyConfig = Field(default_factory=ORBStrategyConfig)
    vwap_mean_reversion: MeanReversionStrategyConfig = Field(
        default_factory=MeanReversionStrategyConfig
    )
    vwap_pullback: VWAPPullbackStrategyConfig = Field(
        default_factory=VWAPPullbackStrategyConfig
    )
    regime_detector: RegimeDetectorConfig = Field(default_factory=RegimeDetectorConfig)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment overrides
    trading_mode: str = "paper"
    environment: str = "production"
    log_level: str = "INFO"

    aws_expected_static_ip: str = ""
    enforce_static_ip_check: bool = True

    kotak_consumer_key: str = ""
    kotak_consumer_secret: str = ""
    kotak_mobile_number: str = ""
    kotak_ucc: str = ""
    kotak_mpin: str = ""
    kotak_totp_secret: str = ""
    kotak_environment: str = "prod"
    kotak_neo_fin_key: str = ""

    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_password: str = ""
    timescale_dsn: str = "postgresql://algo:algo_secret_pass@127.0.0.1:5432/kotak_algo"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_auth_token: str = "dev-token"
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    sebi_algo_tag: str = "KOTAK_ULL_ORB_V1"

    # YAML loaded structured configs
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    universe: list[SymbolConfig] = Field(default_factory=list)
    strategies: StrategiesBundle = Field(default_factory=StrategiesBundle)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_settings(
    settings_yaml: Path | None = None,
    strategies_yaml: Path | None = None,
) -> AppSettings:
    settings_path = settings_yaml or (PROJECT_ROOT / "config" / "settings.yaml")
    strategies_path = strategies_yaml or (PROJECT_ROOT / "config" / "strategies.yaml")

    raw_settings = _load_yaml(settings_path)
    raw_strategies = _load_yaml(strategies_path)

    universe_raw = raw_settings.get("universe", {}).get("symbols", [])
    strat_section = raw_strategies.get("strategies", {})
    regime_section = raw_strategies.get("regime_detector", {})

    base = AppSettings()
    if "app" in raw_settings and "trading_mode" in raw_settings["app"]:
        # Only apply YAML trading_mode if env didn't override from default
        base_mode = raw_settings["app"]["trading_mode"]
        if base.trading_mode == "paper" and base_mode:
            base.trading_mode = base_mode

    if "schedule" in raw_settings:
        base.schedule = ScheduleConfig(**raw_settings["schedule"])
    if "broker" in raw_settings:
        base.broker = BrokerConfig(**raw_settings["broker"])
    if "risk" in raw_settings:
        base.risk = RiskConfig(**raw_settings["risk"])
    if "execution" in raw_settings:
        base.execution = ExecutionConfig(**raw_settings["execution"])
    if "storage" in raw_settings:
        base.storage = StorageConfig(**raw_settings["storage"])
    if universe_raw:
        base.universe = [SymbolConfig(**item) for item in universe_raw]

    base.strategies = StrategiesBundle(
        orb_vwap_momentum=ORBStrategyConfig(**strat_section.get("orb_vwap_momentum", {})),
        vwap_mean_reversion=MeanReversionStrategyConfig(
            **strat_section.get("vwap_mean_reversion", {})
        ),
        regime_detector=RegimeDetectorConfig(**regime_section),
    )
    return base
