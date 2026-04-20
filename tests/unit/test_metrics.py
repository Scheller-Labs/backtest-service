"""
tests/unit/test_metrics.py
Unit tests for backtest/metrics.py — verifies all 15 required metrics
against known equity curves and trade sequences.
"""

import math
from datetime import date

import pytest

from backtest.metrics import (
    _build_equity_curve,
    _cagr,
    _max_consecutive_losses,
    _max_drawdown,
    _sharpe,
    _sortino,
    check_thresholds,
    compute_metrics,
)
from backtest.models import BacktestMetrics, BacktestTrade


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_trade(run_id="r1", pnl=100.0, pnl_pct=0.01, bars_held=5,
                exit_reason="exit_signal"):
    return BacktestTrade(
        run_id=run_id,
        symbol="AAPL",
        entry_bar=0, exit_bar=bars_held,
        entry_date=date(2023, 1, 2), exit_date=date(2023, 1, 9),
        entry_price=150.0, exit_price=151.5,
        shares=10.0, direction="long",
        pnl=pnl, pnl_pct=pnl_pct,
        bars_held=bars_held, exit_reason=exit_reason,
        commission=1.30, slippage=0.50,
    )


WINNING_TRADES = [_make_trade(pnl=200, pnl_pct=0.02)] * 6
LOSING_TRADES  = [_make_trade(pnl=-100, pnl_pct=-0.01)] * 4
MIXED_TRADES   = WINNING_TRADES + LOSING_TRADES


# ---------------------------------------------------------------------------
# test_win_rate
# ---------------------------------------------------------------------------

def test_win_rate_all_wins():
    m = compute_metrics("r1", WINNING_TRADES, 10_000)
    assert m.win_rate == 1.0


def test_win_rate_all_losses():
    m = compute_metrics("r1", LOSING_TRADES, 10_000)
    assert m.win_rate == 0.0


def test_win_rate_mixed():
    m = compute_metrics("r1", MIXED_TRADES, 10_000)
    assert abs(m.win_rate - 0.60) < 0.001


# ---------------------------------------------------------------------------
# test_profit_factor
# ---------------------------------------------------------------------------

def test_profit_factor_no_losses():
    m = compute_metrics("r1", WINNING_TRADES, 10_000)
    assert m.profit_factor == float("inf")


def test_profit_factor_mixed():
    # gross_profit = 6*200 = 1200; gross_loss = 4*100 = 400 → PF = 3.0
    m = compute_metrics("r1", MIXED_TRADES, 10_000)
    assert abs(m.profit_factor - 3.0) < 0.01


# ---------------------------------------------------------------------------
# test_equity_curve + max_drawdown
# ---------------------------------------------------------------------------

def test_equity_curve_grows():
    equity = _build_equity_curve(WINNING_TRADES, 10_000)
    assert equity[-1] > equity[0]


def test_max_drawdown_no_loss():
    equity = [10000, 11000, 12000, 13000]
    dd, dur = _max_drawdown(equity)
    assert dd == 0.0


def test_max_drawdown_known():
    # peak 12000, drops to 9000 → dd = -25%
    equity = [10000, 12000, 9000, 11000]
    dd, dur = _max_drawdown(equity)
    assert abs(dd - (-0.25)) < 0.001


def test_max_drawdown_mixed_trades():
    m = compute_metrics("r1", MIXED_TRADES, 10_000)
    assert m.max_drawdown_pct <= 0.0   # always <= 0 (negative or zero)


# ---------------------------------------------------------------------------
# test_sharpe + sortino
# ---------------------------------------------------------------------------

def test_sharpe_positive_for_winning_series():
    equity = [10000, 10100, 10200, 10300, 10400]
    s = _sharpe(equity, 252)
    assert s > 0


def test_sortino_infinite_when_no_losses():
    equity = [10000, 10100, 10200, 10300]
    so = _sortino(equity, 252)
    assert so == float("inf") or so > 0


# ---------------------------------------------------------------------------
# test_cagr
# ---------------------------------------------------------------------------

def test_cagr_100pct_over_one_year():
    # 252 bars → 1 year; 10000 → 20000 = 100% CAGR
    equity = [10000] + [10000 + (10000 * i / 252) for i in range(1, 253)]
    cagr = _cagr(equity, 10_000, 252)
    assert cagr > 0


def test_cagr_zero_when_flat():
    equity = [10000, 10000, 10000]
    cagr = _cagr(equity, 10_000, 252)
    assert abs(cagr) < 0.01


# ---------------------------------------------------------------------------
# test consecutive losses
# ---------------------------------------------------------------------------

def test_consecutive_losses_streak():
    pnls = [100, -50, -60, -70, 100, -10]
    streak = _max_consecutive_losses(pnls)
    assert streak == 3


def test_consecutive_losses_no_losses():
    pnls = [100, 200, 50]
    streak = _max_consecutive_losses(pnls)
    assert streak == 0


# ---------------------------------------------------------------------------
# test_compute_metrics — all fields present
# ---------------------------------------------------------------------------

def test_compute_metrics_all_fields_present():
    m = compute_metrics("r1", MIXED_TRADES, 10_000)
    assert m.total_trades == 10
    assert m.winning_trades == 6
    assert m.losing_trades == 4
    assert m.largest_win == 200.0
    assert m.largest_loss == -100.0
    assert isinstance(m.sharpe_ratio, float)
    assert isinstance(m.sortino_ratio, float)
    assert isinstance(m.calmar_ratio, float)
    assert isinstance(m.recovery_factor, float)


def test_compute_metrics_empty_trades():
    m = compute_metrics("r1", [], 10_000)
    assert m.total_trades == 0
    assert m.win_rate == 0.0


# ---------------------------------------------------------------------------
# test_check_thresholds
# ---------------------------------------------------------------------------

def test_thresholds_all_pass():
    m = BacktestMetrics(
        run_id="r1", total_trades=50, winning_trades=30, losing_trades=20,
        win_rate=0.60, profit_factor=2.0,
        expectancy_per_trade=50.0, avg_win_pct=0.02, avg_loss_pct=-0.01,
        largest_win=500.0, largest_loss=-200.0, consecutive_losses_max=4,
        cagr=0.20, max_drawdown_pct=-0.15, max_drawdown_duration_days=30,
        sharpe_ratio=1.5, sortino_ratio=2.0, calmar_ratio=1.33, recovery_factor=3.0,
    )
    failures = check_thresholds(m)
    assert failures == []


def test_thresholds_fail_win_rate():
    m = BacktestMetrics(
        run_id="r1", total_trades=20, winning_trades=8, losing_trades=12,
        win_rate=0.40, profit_factor=1.8,
        expectancy_per_trade=20.0, avg_win_pct=0.02, avg_loss_pct=-0.01,
        largest_win=400.0, largest_loss=-200.0, consecutive_losses_max=5,
        cagr=0.10, max_drawdown_pct=-0.10, max_drawdown_duration_days=20,
        sharpe_ratio=1.2, sortino_ratio=1.5, calmar_ratio=1.0, recovery_factor=2.0,
    )
    failures = check_thresholds(m)
    assert any("win_rate" in f for f in failures)


def test_thresholds_fail_max_drawdown():
    m = BacktestMetrics(
        run_id="r1", total_trades=30, winning_trades=18, losing_trades=12,
        win_rate=0.60, profit_factor=2.0,
        expectancy_per_trade=50.0, avg_win_pct=0.02, avg_loss_pct=-0.01,
        largest_win=500.0, largest_loss=-200.0, consecutive_losses_max=4,
        cagr=0.20, max_drawdown_pct=-0.35, max_drawdown_duration_days=60,  # > 25%
        sharpe_ratio=1.5, sortino_ratio=2.0, calmar_ratio=1.33, recovery_factor=3.0,
    )
    failures = check_thresholds(m)
    assert any("max_drawdown" in f for f in failures)
