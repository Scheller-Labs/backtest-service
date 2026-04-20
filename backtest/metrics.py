"""
backtest/metrics.py
Computes all required backtest metrics from an equity curve and trade list.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from backtest.models import BacktestMetrics, BacktestTrade

# Pass/fail thresholds
THRESHOLDS = {
    "win_rate":               {"min": 0.50, "label": "win_rate >= 0.50"},
    "profit_factor":          {"min": 1.50, "label": "profit_factor >= 1.50"},
    "max_drawdown_pct":       {"max": 0.25, "label": "max_drawdown_pct <= 0.25"},
    "sharpe_ratio":           {"min": 1.00, "label": "sharpe_ratio >= 1.0"},
    "consecutive_losses_max": {"max": 8,    "label": "consecutive_losses_max <= 8"},
    # walk_forward_efficiency checked separately in walk_forward.py
}


def compute_metrics(
    run_id: str,
    trades: list[BacktestTrade],
    initial_capital: float,
    trading_days_per_year: int = 252,
) -> BacktestMetrics:
    """
    Compute the full set of backtest metrics.

    Args:
        run_id: Backtest run UUID.
        trades: Completed trade list from signal_runner.
        initial_capital: Starting capital.
        trading_days_per_year: For annualisation (default 252).

    Returns:
        BacktestMetrics instance with all fields populated.
    """
    if not trades:
        return _empty_metrics(run_id)

    pnls = [t.pnl for t in trades]
    pnl_pcts = [t.pnl_pct for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_trades = len(trades)
    winning_trades = len(wins)
    losing_trades = len(losses)
    win_rate = winning_trades / total_trades

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    avg_win_pct = (
        float(np.mean([t.pnl_pct for t in trades if t.pnl > 0])) if wins else 0.0
    )
    avg_loss_pct = (
        float(np.mean([t.pnl_pct for t in trades if t.pnl <= 0])) if losses else 0.0
    )

    expectancy = float(np.mean(pnls))

    # ── Equity curve ─────────────────────────────────────────────────────────
    equity = _build_equity_curve(trades, initial_capital)
    max_dd_pct, max_dd_duration = _max_drawdown(equity)
    cagr = _cagr(equity, initial_capital, trading_days_per_year)
    sharpe = _sharpe(equity, trading_days_per_year)
    sortino = _sortino(equity, trading_days_per_year)
    net_profit = equity[-1] - initial_capital if len(equity) > 0 else 0.0
    calmar = cagr / abs(max_dd_pct) if max_dd_pct != 0 else float("inf")
    recovery = net_profit / abs(max_dd_pct * initial_capital) if max_dd_pct != 0 else float("inf")

    # ── Streak ───────────────────────────────────────────────────────────────
    consec_losses = _max_consecutive_losses(pnls)

    return BacktestMetrics(
        run_id=run_id,
        total_trades=total_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        win_rate=round(win_rate, 4),
        profit_factor=round(profit_factor, 4),
        expectancy_per_trade=round(expectancy, 2),
        avg_win_pct=round(avg_win_pct, 4),
        avg_loss_pct=round(avg_loss_pct, 4),
        largest_win=round(max(wins, default=0.0), 2),
        largest_loss=round(min(losses, default=0.0), 2),
        consecutive_losses_max=consec_losses,
        cagr=round(cagr, 4),
        max_drawdown_pct=round(max_dd_pct, 4),
        max_drawdown_duration_days=max_dd_duration,
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        calmar_ratio=round(calmar, 4),
        recovery_factor=round(recovery, 4),
    )


def check_thresholds(metrics: BacktestMetrics) -> list[str]:
    """Return a list of threshold violations (empty = all pass)."""
    failures: list[str] = []
    t = THRESHOLDS
    if metrics.win_rate < t["win_rate"]["min"]:
        failures.append(f"win_rate={metrics.win_rate:.4f} < {t['win_rate']['min']}")
    if metrics.profit_factor < t["profit_factor"]["min"]:
        failures.append(f"profit_factor={metrics.profit_factor:.4f} < {t['profit_factor']['min']}")
    if abs(metrics.max_drawdown_pct) > t["max_drawdown_pct"]["max"]:
        failures.append(f"max_drawdown_pct={metrics.max_drawdown_pct:.4f} > {t['max_drawdown_pct']['max']}")
    if metrics.sharpe_ratio < t["sharpe_ratio"]["min"]:
        failures.append(f"sharpe_ratio={metrics.sharpe_ratio:.4f} < {t['sharpe_ratio']['min']}")
    if metrics.consecutive_losses_max > t["consecutive_losses_max"]["max"]:
        failures.append(f"consecutive_losses_max={metrics.consecutive_losses_max} > {t['consecutive_losses_max']['max']}")
    return failures


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_equity_curve(trades: list[BacktestTrade], initial_capital: float) -> list[float]:
    curve = [initial_capital]
    equity = initial_capital
    for t in trades:
        equity += t.pnl
        curve.append(equity)
    return curve


def _max_drawdown(equity: list[float]) -> tuple[float, int]:
    """Return (max_drawdown_pct as negative, max_drawdown_duration_days)."""
    if len(equity) < 2:
        return 0.0, 0
    arr = np.array(equity, dtype=float)
    peak = arr[0]
    max_dd = 0.0
    dd_start = 0
    max_dur = 0
    cur_start = 0
    for i, v in enumerate(arr):
        if v > peak:
            peak = v
            cur_start = i
        dd = (v - peak) / peak if peak != 0 else 0.0
        if dd < max_dd:
            max_dd = dd
            max_dur = i - cur_start
    return max_dd, max_dur


def _cagr(equity: list[float], initial_capital: float, trading_days_per_year: int) -> float:
    if len(equity) < 2 or initial_capital <= 0:
        return 0.0
    n_bars = len(equity) - 1
    years = n_bars / trading_days_per_year
    if years <= 0:
        return 0.0
    final = equity[-1]
    if final <= 0:
        return -1.0
    return (final / initial_capital) ** (1 / years) - 1


def _sharpe(equity: list[float], trading_days_per_year: int) -> float:
    if len(equity) < 3:
        return 0.0
    arr = np.array(equity, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    if sigma == 0:
        return 0.0
    return float(mu / sigma * math.sqrt(trading_days_per_year))


def _sortino(equity: list[float], trading_days_per_year: int) -> float:
    if len(equity) < 3:
        return 0.0
    arr = np.array(equity, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    mu = returns.mean()
    downside = returns[returns < 0]
    if len(downside) == 0:
        return float("inf")
    dd_std = downside.std(ddof=1)
    if dd_std == 0:
        return 0.0
    return float(mu / dd_std * math.sqrt(trading_days_per_year))


def _max_consecutive_losses(pnls: list[float]) -> int:
    max_streak = 0
    streak = 0
    for p in pnls:
        if p <= 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return max_streak


def _empty_metrics(run_id: str) -> BacktestMetrics:
    return BacktestMetrics(
        run_id=run_id,
        total_trades=0, winning_trades=0, losing_trades=0,
        win_rate=0.0, profit_factor=0.0, expectancy_per_trade=0.0,
        avg_win_pct=0.0, avg_loss_pct=0.0,
        largest_win=0.0, largest_loss=0.0, consecutive_losses_max=0,
        cagr=0.0, max_drawdown_pct=0.0, max_drawdown_duration_days=0,
        sharpe_ratio=0.0, sortino_ratio=0.0, calmar_ratio=0.0,
        recovery_factor=0.0,
    )
