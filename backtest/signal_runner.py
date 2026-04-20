"""
backtest/signal_runner.py
Evaluates strategy signal conditions against each bar in a OHLCV+indicators
DataFrame. Returns a list of BacktestTrade objects.

Signal conditions are Python boolean expressions that are eval()'d against a
namespace built from the current bar's indicator values plus position state.
"""

from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from backtest.models import BacktestTrade, StrategySpec

logger = logging.getLogger(__name__)


def _build_bar_namespace(row: pd.Series, capital: float, position: dict | None) -> dict[str, Any]:
    """Build the eval() namespace for a single bar."""
    ns: dict[str, Any] = {k: v for k, v in row.items()}

    # Convenience shorthands
    ns["capital"] = capital
    ns["in_position"] = position is not None
    ns["position_pnl_pct"] = 0.0
    ns["bars_held"] = 0
    ns["days_held"] = 0
    ns["max_credit_received"] = 0.0
    ns["pnl_pct_of_max_credit"] = 0.0
    ns["premium_collected_pct"] = 0.0

    if position is not None:
        entry_price = position["entry_price"]
        bars = position["bars_held"]
        if entry_price and entry_price != 0:
            ns["position_pnl_pct"] = (row["close"] - entry_price) / entry_price
        ns["bars_held"] = bars
        ns["days_held"] = bars  # alias used by options conditions

        # Options P&L approximation:
        # Treat entry premium as a credit (short premium strategy).
        # Approximate credit as ATR-based proxy: 1 ATR at entry ≈ max credit.
        max_credit = position.get("max_credit", entry_price * 0.02)
        ns["max_credit_received"] = max_credit
        current_pnl = (entry_price - float(row["close"])) * position.get("shares", 1.0)
        ns["pnl_pct_of_max_credit"] = (
            current_pnl / max_credit if max_credit != 0 else 0.0
        )
        ns["premium_collected_pct"] = ns["pnl_pct_of_max_credit"]

    # Numeric safety: replace NaN with None so conditions can test "is not None"
    for k, v in ns.items():
        if isinstance(v, float) and math.isnan(v):
            ns[k] = None

    return ns


# Safe subset of builtins available inside condition expressions.
# Allows abs(), round(), min(), max(), int(), float(), bool(), len().
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "round": round, "min": min, "max": max,
    "int": int, "float": float, "bool": bool, "len": len,
    "True": True, "False": False, "None": None,
}


def _eval_conditions(conditions: list[str], ns: dict[str, Any]) -> bool:
    """Evaluate a list of boolean conditions. All must be True."""
    for cond in conditions:
        try:
            result = eval(cond, {"__builtins__": _SAFE_BUILTINS}, ns)  # noqa: S307
            if not result:
                return False
        except Exception as exc:
            logger.debug("Condition eval error [%s]: %s", cond, exc)
            return False
    return True


def run_signals(
    df: pd.DataFrame,
    spec: StrategySpec,
    run_id: str,
    initial_capital: float,
    commission: float,
    slippage_pct: float,
) -> list[BacktestTrade]:
    """
    Simulate the strategy bar-by-bar.

    Args:
        df: OHLCV + indicator DataFrame (from indicators.compute_indicators).
        spec: Validated StrategySpec.
        run_id: Backtest run UUID (embedded in each BacktestTrade).
        initial_capital: Starting capital in dollars.
        commission: Dollar commission per trade (entry + exit).
        slippage_pct: Fractional slippage applied to fill price.

    Returns:
        List of completed BacktestTrade objects.
    """
    trades: list[BacktestTrade] = []
    capital = initial_capital
    position: dict | None = None

    for i, (_, row) in enumerate(df.iterrows()):
        ns = _build_bar_namespace(row, capital, position)

        # ── Filter pass: skip if any filter condition is False ────────────────
        if spec.filter_conditions and not _eval_conditions(spec.filter_conditions, ns):
            if position:
                position["bars_held"] += 1
                if position["bars_held"] >= spec.max_holding_bars:
                    # Time stop
                    trade = _close_position(position, row, i, "max_holding",
                                            commission, slippage_pct, run_id)
                    trades.append(trade)
                    capital += trade.pnl
                    position = None
            continue

        # ── Manage open position ──────────────────────────────────────────────
        if position is not None:
            position["bars_held"] += 1

            # Stop signal (checked before exit)
            if _eval_conditions(spec.stop_conditions, ns):
                trade = _close_position(position, row, i, "stop_signal",
                                        commission, slippage_pct, run_id)
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

            # Exit signal
            if _eval_conditions(spec.exit_conditions, ns):
                trade = _close_position(position, row, i, "exit_signal",
                                        commission, slippage_pct, run_id)
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

            # Time stop
            if position["bars_held"] >= spec.max_holding_bars:
                trade = _close_position(position, row, i, "max_holding",
                                        commission, slippage_pct, run_id)
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

        # ── Entry ─────────────────────────────────────────────────────────────
        if position is None and len(trades) == 0 or position is None:
            if _eval_conditions(spec.entry_conditions, ns):
                # Position sizing
                try:
                    atr = float(row.get("atr_14") or row.get("close") * 0.02)
                    risk_per_share = atr if atr > 0 else float(row["close"]) * 0.01
                    shares = (capital * spec.per_trade_risk_pct) / risk_per_share
                    shares = max(1.0, shares)
                except Exception:
                    shares = 1.0

                fill_price = float(row["close"]) * (1 + slippage_pct)
                atr_val = float(row.get("atr_14") or fill_price * 0.02)
                position = {
                    "entry_bar": i,
                    "entry_date": row.get("timestamp", row.name),
                    "entry_price": fill_price,
                    "shares": shares,
                    "bars_held": 0,
                    # Approximate max credit for options P&L tracking
                    "max_credit": atr_val * shares,
                }

    # Close any open position at end of data
    if position is not None and not df.empty:
        last_row = df.iloc[-1]
        trade = _close_position(
            position, last_row, len(df) - 1, "end_of_data",
            commission, slippage_pct, run_id
        )
        trades.append(trade)

    return trades


def _close_position(
    position: dict,
    row: pd.Series,
    bar_index: int,
    reason: str,
    commission: float,
    slippage_pct: float,
    run_id: str,
) -> BacktestTrade:
    """Create a BacktestTrade for a closed position."""
    exit_price = float(row["close"]) * (1 - slippage_pct)
    entry_price = position["entry_price"]
    shares = position["shares"]
    gross_pnl = (exit_price - entry_price) * shares
    total_commission = commission * 2   # entry + exit
    net_pnl = gross_pnl - total_commission - (exit_price * shares * slippage_pct)

    entry_date = position["entry_date"]
    exit_date = row.get("timestamp", row.name)
    # Normalise to date
    if hasattr(entry_date, "date"):
        entry_date = entry_date.date()
    if hasattr(exit_date, "date"):
        exit_date = exit_date.date()

    pnl_pct = net_pnl / (entry_price * shares) if entry_price * shares != 0 else 0.0

    return BacktestTrade(
        run_id=run_id,
        symbol=str(row.get("symbol", "UNKNOWN")),
        entry_bar=position["entry_bar"],
        exit_bar=bar_index,
        entry_date=entry_date,
        exit_date=exit_date,
        entry_price=entry_price,
        exit_price=exit_price,
        shares=shares,
        direction="long",
        pnl=net_pnl,
        pnl_pct=pnl_pct,
        bars_held=position["bars_held"],
        exit_reason=reason,
        commission=total_commission,
        slippage=exit_price * shares * slippage_pct,
    )
