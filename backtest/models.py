"""
backtest/models.py
All Pydantic v2 models for the backtest-service.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SpreadType = Literal[
    "short_put_spread",
    "short_call_spread",
    "iron_condor",
]


# ---------------------------------------------------------------------------
# Strategy specification (input)
# ---------------------------------------------------------------------------

class StrategySpec(BaseModel):
    """
    Machine-readable strategy specification loaded from a JSON/YAML file.
    All condition fields are Python boolean expressions evaluated per-bar
    against a namespace of pre-computed indicator values.
    """
    name: str
    version: str = "1.0"
    asset_class: Literal[
        "equities", "options", "equity_options", "futures", "multi-leg"
    ] = "equities"
    timeframe: Literal["intraday", "daily", "swing", "position"] = "swing"

    # Signal conditions — Python-evaluable boolean expressions.
    # Available variables in eval scope: open, high, low, close, volume,
    # sma_20, sma_50, sma_200, ema_9, ema_21, rsi_14, macd, macd_signal,
    # macd_hist, atr_14, bb_upper, bb_lower, bb_pct, obv, adx_14,
    # iv_rank, iv_percentile, vix (when applicable).
    entry_conditions: list[str]
    exit_conditions: list[str]
    stop_conditions: list[str]
    filter_conditions: list[str] = Field(default_factory=list)

    # Position management
    position_sizing_formula: str = "risk_pct * capital / atr_14"
    max_holding_bars: int = 10
    max_concurrent_positions: int = 1
    per_trade_risk_pct: float = 0.01      # must be <= 0.02

    # IV / options data
    requires_options_data: bool = False
    # When True, the backtest engine fetches IV rank history from the market-data
    # service and joins it onto the OHLCV DataFrame before signal evaluation.
    # Exposes: iv_rank (0-100), iv_percentile (0-100), current_iv (decimal),
    #          hv_30 (30-day realised vol), iv_hv_ratio (current_iv / hv_30).
    # Pre-requisite: run `market-data iv-rank-backfill --symbol <SYM>` first.

    # Optional metadata
    description: str = ""
    instruments: list[str] = Field(default_factory=list)

    @field_validator("per_trade_risk_pct")
    @classmethod
    def cap_risk(cls, v: float) -> float:
        if v > 0.02:
            raise ValueError("per_trade_risk_pct must be <= 0.02 (2% per-trade cap)")
        return v


# ---------------------------------------------------------------------------
# Backtest run lifecycle
# ---------------------------------------------------------------------------

class BacktestRun(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    strategy_name: str
    strategy_version: str = "1.0"
    symbol: str
    start_date: date
    end_date: date
    initial_capital: float
    commission_per_contract: float
    slippage_pct: float
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: Literal["pending", "running", "complete", "failed"] = "pending"
    error_message: Optional[str] = None


class BacktestTrade(BaseModel):
    trade_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str
    symbol: str
    entry_bar: int                        # bar index
    exit_bar: int
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    shares: float                         # or contracts
    direction: Literal["long", "short"] = "long"
    pnl: float                            # net of commission + slippage
    pnl_pct: float
    bars_held: int
    exit_reason: Literal["exit_signal", "stop_signal", "max_holding", "end_of_data"]
    commission: float
    slippage: float


class BacktestMetrics(BaseModel):
    run_id: str
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float                       # 0.0–1.0
    profit_factor: float                  # gross_profit / |gross_loss|; inf when no losses
    expectancy_per_trade: float           # avg dollar PnL per trade
    avg_win_pct: float
    avg_loss_pct: float
    largest_win: float
    largest_loss: float
    consecutive_losses_max: int
    # Equity curve statistics
    cagr: float                           # compound annual growth rate
    max_drawdown_pct: float               # peak-to-trough
    max_drawdown_duration_days: int
    sharpe_ratio: float                   # annualized, rf=0
    sortino_ratio: float                  # annualized, downside deviation
    calmar_ratio: float                   # cagr / |max_drawdown_pct|
    recovery_factor: float                # net_profit / |max_drawdown|
    # Walk-forward specific (filled by walk_forward.py)
    is_sharpe: Optional[float] = None
    oos_sharpe: Optional[float] = None
    walk_forward_efficiency: Optional[float] = None  # oos_sharpe / is_sharpe
    is_metrics: Optional[dict[str, Any]] = None
    oos_metrics: Optional[dict[str, Any]] = None


class BacktestReport(BaseModel):
    run: BacktestRun
    metrics: BacktestMetrics
    equity_curve_url: Optional[str] = None   # MinIO Parquet path
    trade_count: int
    # Pass/fail summary
    passed: bool
    failures: list[str] = Field(default_factory=list)   # threshold violations


# ---------------------------------------------------------------------------
# Options spread specification (for options-sim command)
# ---------------------------------------------------------------------------

class OptionsSpreadSpec(BaseModel):
    """
    Strategy spec for the options-sim command.

    P&L is computed from option premium changes (Black-Scholes with stored IV),
    not underlying price changes. This gives realistic options strategy metrics.

    Pre-requisite: run `market-data iv-rank-backfill --symbol <SYM>` first.

    Example spec (vrp_short_put_spread.json):
    {
      "name": "vrp_short_put_spread",
      "spread_type": "short_put_spread",
      "target_dte": 21,
      "short_delta": 0.30,
      "long_delta": 0.15,
      "profit_target_pct": 0.50,
      "stop_loss_pct": 2.00,
      "max_holding_bars": 15,
      "entry_conditions": [
        "iv_rank is not None and iv_rank >= 30",
        "close > sma_50",
        "not in_position"
      ],
      "filter_conditions": [],
      "exit_conditions": [],
      "per_trade_risk_pct": 0.02
    }
    """
    name: str
    version: str = "1.0"
    spread_type: SpreadType = "short_put_spread"

    # Entry/exit conditions (same Python-evaluable expressions as StrategySpec)
    entry_conditions: list[str]
    exit_conditions: list[str] = Field(default_factory=list)
    filter_conditions: list[str] = Field(default_factory=list)

    # Spread parameters
    target_dte: int = 21           # days to expiration at entry
    short_delta: float = 0.30      # short leg absolute delta (e.g. 0.30 = 30-delta)
    long_delta: float = 0.15       # long (protective) leg absolute delta

    # Exit rules (premium-based — applied automatically, no need for exit_conditions)
    profit_target_pct: float = 0.50    # take profit when 50% of credit received
    stop_loss_pct: float = 2.00        # stop when spread value = 2× credit (200% loss)
    max_holding_bars: int = 15

    # Position management
    max_concurrent_positions: int = 1
    per_trade_risk_pct: float = 0.02   # fraction of capital risked per trade

    # Black-Scholes assumption
    risk_free_rate: float = 0.05

    @field_validator("per_trade_risk_pct")
    @classmethod
    def cap_risk(cls, v: float) -> float:
        if v > 0.02:
            raise ValueError("per_trade_risk_pct must be <= 0.02")
        return v


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

class WalkForwardWindow(BaseModel):
    window_index: int
    is_start: date
    is_end: date
    oos_start: date
    oos_end: date
    is_run_id: str
    oos_run_id: str
    is_sharpe: float
    oos_sharpe: float
    efficiency: float                     # oos_sharpe / is_sharpe


class WalkForwardReport(BaseModel):
    strategy_name: str
    symbol: str
    windows: list[WalkForwardWindow]
    avg_efficiency: float
    avg_oos_sharpe: float
    passed: bool                          # avg_efficiency >= 0.70
