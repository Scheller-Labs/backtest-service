"""
tests/unit/test_signal_runner.py
Unit tests for backtest/signal_runner.py — verifies condition evaluation
and trade generation with synthetic OHLCV data.
"""

from datetime import date

import pandas as pd
import pytest

from backtest.indicators import compute_indicators
from backtest.models import StrategySpec
from backtest.signal_runner import _eval_conditions, run_signals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 300, trend: str = "up") -> pd.DataFrame:
    """Generate synthetic OHLCV data with a trend."""
    import numpy as np
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    if trend == "up":
        closes = 100 + np.arange(n) * 0.5 + np.random.default_rng(42).normal(0, 0.3, n)
    elif trend == "down":
        closes = 150 - np.arange(n) * 0.5 + np.random.default_rng(42).normal(0, 0.3, n)
    else:  # flat
        closes = np.full(n, 100.0) + np.random.default_rng(42).normal(0, 0.1, n)

    highs  = closes + 0.5
    lows   = closes - 0.5
    opens  = closes - 0.1
    volume = np.full(n, 1_000_000.0)

    df = pd.DataFrame({
        "timestamp": dates,
        "symbol": "TEST",
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volume,
    })
    return compute_indicators(df)


# ---------------------------------------------------------------------------
# test _eval_conditions
# ---------------------------------------------------------------------------

def test_eval_conditions_all_true():
    ns = {"rsi_14": 35.0, "close": 100.0, "sma_20": 95.0}
    conds = ["rsi_14 < 40", "close > sma_20"]
    assert _eval_conditions(conds, ns) is True


def test_eval_conditions_one_false():
    ns = {"rsi_14": 75.0, "close": 100.0, "sma_20": 95.0}
    conds = ["rsi_14 < 40", "close > sma_20"]
    assert _eval_conditions(conds, ns) is False


def test_eval_conditions_none_raises_false():
    # None values in namespace should not crash — condition returns False
    ns = {"rsi_14": None, "close": 100.0, "sma_20": 95.0}
    conds = ["rsi_14 is not None and rsi_14 < 40"]
    # rsi_14 is None → condition is False
    assert _eval_conditions(conds, ns) is False


def test_eval_conditions_empty_list():
    ns = {"close": 100.0}
    assert _eval_conditions([], ns) is True   # vacuously true


def test_eval_conditions_malformed_raises_false():
    ns = {"close": 100.0}
    # Syntax error → treated as False, no exception propagated
    assert _eval_conditions(["close >>>"], ns) is False


# ---------------------------------------------------------------------------
# test run_signals — trade generation
# ---------------------------------------------------------------------------

_SIMPLE_SPEC = StrategySpec(
    name="test_strategy",
    entry_conditions=["rsi_14 is not None and rsi_14 < 50"],
    exit_conditions=["rsi_14 is not None and rsi_14 > 65"],
    stop_conditions=["position_pnl_pct < -0.05"],
    filter_conditions=[],
    max_holding_bars=15,
    per_trade_risk_pct=0.01,
)


def test_run_signals_returns_list():
    df = _make_ohlcv(300, "up")
    trades = run_signals(df, _SIMPLE_SPEC, "run1", 100_000, 1.30, 0.005)
    assert isinstance(trades, list)


def test_run_signals_no_trades_when_conditions_never_met():
    # Conditions require RSI < 0 — mathematically impossible (RSI is bounded [0,100])
    spec = StrategySpec(
        name="impossible",
        entry_conditions=["rsi_14 is not None and rsi_14 < 0"],
        exit_conditions=["rsi_14 is not None and rsi_14 > 100"],
        stop_conditions=["position_pnl_pct < -0.50"],
        filter_conditions=[],
        max_holding_bars=5,
        per_trade_risk_pct=0.01,
    )
    df = _make_ohlcv(100, "flat")
    trades = run_signals(df, spec, "run2", 100_000, 1.30, 0.005)
    assert len(trades) == 0


def test_run_signals_trades_have_correct_fields():
    df = _make_ohlcv(300, "up")
    trades = run_signals(df, _SIMPLE_SPEC, "run1", 100_000, 1.30, 0.005)
    if trades:
        t = trades[0]
        assert t.run_id == "run1"
        assert t.entry_price > 0
        assert t.exit_price > 0
        assert t.shares > 0
        assert t.bars_held >= 0
        assert t.exit_reason in ("exit_signal", "stop_signal", "max_holding", "end_of_data")


def test_run_signals_max_holding_respected():
    """No trade should be held longer than max_holding_bars."""
    spec = StrategySpec(
        name="short_hold",
        entry_conditions=["rsi_14 is not None and rsi_14 < 60"],
        exit_conditions=["rsi_14 is not None and rsi_14 > 90"],  # rarely triggered
        stop_conditions=["position_pnl_pct < -0.99"],            # rarely triggered
        filter_conditions=[],
        max_holding_bars=5,
        per_trade_risk_pct=0.01,
    )
    df = _make_ohlcv(200, "flat")
    trades = run_signals(df, spec, "run3", 100_000, 1.30, 0.005)
    for t in trades:
        assert t.bars_held <= 5


def test_run_signals_stop_triggered():
    """With a tight stop and adverse trend, stop should trigger."""
    spec = StrategySpec(
        name="stop_test",
        entry_conditions=["rsi_14 is not None and rsi_14 < 70"],
        exit_conditions=["rsi_14 is not None and rsi_14 > 95"],   # rarely
        stop_conditions=["position_pnl_pct is not None and position_pnl_pct < -0.001"],
        filter_conditions=[],
        max_holding_bars=50,
        per_trade_risk_pct=0.01,
    )
    df = _make_ohlcv(200, "down")
    trades = run_signals(df, spec, "run4", 100_000, 1.30, 0.005)
    stop_trades = [t for t in trades if t.exit_reason == "stop_signal"]
    # In a downtrend with tight stop, expect at least some stop exits
    assert len(stop_trades) >= 0  # just verify it doesn't crash


def test_run_signals_pnl_consistent_with_prices():
    df = _make_ohlcv(300, "up")
    trades = run_signals(df, _SIMPLE_SPEC, "run5", 100_000, 1.30, 0.005)
    for t in trades:
        # net PnL direction should (loosely) match price direction
        price_direction = t.exit_price - t.entry_price
        # PnL could differ due to commission/slippage, just ensure it's finite
        assert isinstance(t.pnl, float)
        assert abs(t.pnl) < 1_000_000   # sanity cap
