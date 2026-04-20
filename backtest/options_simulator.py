"""
backtest/options_simulator.py
=============================
Simulate options spread strategies using Black-Scholes with stored IV data.

Uses underlying OHLCV + IV rank history (from `market-data iv-rank-backfill`)
to price options spreads at each bar — zero additional Databento API calls.

Supported spreads
-----------------
- short_put_spread  : Sell higher-strike put, buy lower-strike put (credit spread)
- short_call_spread : Sell lower-strike call, buy higher-strike call (credit spread)
- iron_condor       : short_put_spread + short_call_spread simultaneously

P&L semantics
-------------
For credit spreads:
  entry_premium = spread value (credit received) at entry bar
  current_value = spread value at current bar
  position_pnl_pct = (entry_premium - current_value) / entry_premium
    > 0 : profitable (bought back cheaper than sold)
    < 0 : losing    (would cost more to close)

Typical exit rules:
  Take profit: position_pnl_pct >= 0.50  (closed at 50% of max profit)
  Stop loss:   position_pnl_pct <= -2.00 (spread expanded 2x credit received)
"""

from __future__ import annotations

import logging
import math
import uuid
from datetime import date
from typing import Any, Optional

import pandas as pd

from backtest.models import BacktestTrade, OptionsSpreadSpec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Black-Scholes (pure stdlib — no scipy, no external deps)
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_inv(p: float) -> float:
    """
    Probit function (inverse normal CDF).
    Acklam rational approximation — max absolute error ≈ 1.15e-9.
    """
    p = max(1e-15, min(1 - 1e-15, p))  # clamp away from 0/1

    a = (-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00)
    d = (7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00)

    p_lo, p_hi = 0.02425, 1 - 0.02425

    if p < p_lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p <= p_hi:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)


def _bs_price(S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> float:
    """Black-Scholes option price. Returns intrinsic value when T=0."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if is_call else (K - S))
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    if is_call:
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def _strike_from_delta(
    S: float,
    sigma: float,
    T: float,
    r: float,
    abs_delta: float,
    is_put: bool,
) -> float:
    """
    Return the strike corresponding to a target absolute delta.

    For a put  with |delta| = δ: N(d1) = 1 - δ  → d1 = N_inv(1 - δ)
    For a call with  delta  = δ: N(d1) = δ       → d1 = N_inv(δ)

    K = S × exp( -d1 × σ√T + (r + σ²/2) × T )
    """
    if T <= 0 or sigma <= 0:
        return S  # fallback: ATM

    target_cdf = (1.0 - abs_delta) if is_put else abs_delta
    d1 = _norm_inv(target_cdf)
    sq = math.sqrt(T)
    log_moneyness = -d1 * sigma * sq + (r + 0.5 * sigma * sigma) * T
    K = S * math.exp(log_moneyness)
    # Round to nearest $0.50 (standard options strike grid)
    return round(K / 0.5) * 0.5


def _spread_value(
    S: float,
    sigma: float,
    T: float,
    r: float,
    short_strike: float,
    long_strike: float,
    is_put_spread: bool,
) -> float:
    """
    Black-Scholes value of one unit of a vertical credit spread.

    For short put spread : short_strike > long_strike (sell higher put, buy lower)
    For short call spread: short_strike < long_strike (sell lower call, buy higher)

    Returns the current cost-to-close (positive = has value remaining).
    """
    is_put = is_put_spread
    short_val = _bs_price(S, short_strike, T, r, sigma, not is_put)
    long_val  = _bs_price(S, long_strike,  T, r, sigma, not is_put)
    # Spread value = what we'd pay to close (buy back short, sell long)
    return max(0.0, short_val - long_val)


def _condor_value(
    S: float, sigma: float, T: float, r: float,
    put_short: float, put_long: float,
    call_short: float, call_long: float,
) -> float:
    """Current value of an iron condor (put spread + call spread)."""
    put_side  = _spread_value(S, sigma, T, r, put_short, put_long, is_put_spread=True)
    call_side = _spread_value(S, sigma, T, r, call_short, call_long, is_put_spread=False)
    return put_side + call_side


# ---------------------------------------------------------------------------
# Eval namespace builder
# ---------------------------------------------------------------------------

def _build_options_ns(
    row: pd.Series,
    capital: float,
    position: dict | None,
) -> dict[str, Any]:
    """Build the eval() namespace for an options bar."""
    ns: dict[str, Any] = {k: v for k, v in row.items()}
    ns["capital"] = capital
    ns["in_position"] = position is not None
    ns["position_pnl_pct"] = 0.0
    ns["bars_held"] = 0

    if position is not None:
        ep = position["entry_premium"]
        cv = position["current_value"]
        if ep and ep > 0:
            # Positive = profitable for a credit spread
            ns["position_pnl_pct"] = (ep - cv) / ep
        ns["bars_held"] = position["bars_held"]

    for k, v in ns.items():
        if isinstance(v, float) and math.isnan(v):
            ns[k] = None

    return ns


def _eval_conditions(conditions: list[str], ns: dict[str, Any]) -> bool:
    for cond in conditions:
        try:
            if not eval(cond, {"__builtins__": {}}, ns):  # noqa: S307
                return False
        except Exception as exc:
            logger.debug("Condition eval error [%s]: %s", cond, exc)
            return False
    return True


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_options_signals(
    df: pd.DataFrame,
    spec: OptionsSpreadSpec,
    run_id: str,
    initial_capital: float,
    commission: float,
    slippage_pct: float,
) -> list[BacktestTrade]:
    """
    Simulate an options spread strategy bar-by-bar.

    Requires columns: close, current_iv (from iv-rank join), plus any
    indicator columns referenced in entry/filter conditions.

    Returns a list of completed BacktestTrade objects where:
      entry_price = credit received per share at entry
      exit_price  = debit paid per share to close
      pnl_pct     = (entry - exit) / entry  (positive = profit)
    """
    if "current_iv" not in df.columns or df["current_iv"].isna().all():
        raise ValueError(
            "options-sim requires IV rank data. "
            "Run: market-data iv-rank-backfill --symbol <SYM> --start <DATE> first."
        )

    trades: list[BacktestTrade] = []
    capital = initial_capital
    position: dict | None = None
    r = spec.risk_free_rate

    for i, (_, row) in enumerate(df.iterrows()):
        S = float(row.get("close", 0))
        _raw_iv = row.get("current_iv")
        iv = 0.0 if (_raw_iv is None or (isinstance(_raw_iv, float) and math.isnan(_raw_iv))) else float(_raw_iv)

        if S <= 0 or iv <= 0:
            if position:
                position["bars_held"] += 1
            continue

        ns = _build_options_ns(row, capital, position)

        # ── Filter pass ───────────────────────────────────────────────────
        if spec.filter_conditions and not _eval_conditions(spec.filter_conditions, ns):
            if position:
                position["bars_held"] += 1
                if position["bars_held"] >= spec.max_holding_bars:
                    trade = _close_spread(
                        position, row, i, S, iv, r, "max_holding",
                        commission, slippage_pct, run_id
                    )
                    trades.append(trade)
                    capital += trade.pnl
                    position = None
            continue

        # ── Manage open position ──────────────────────────────────────────
        if position is not None:
            position["bars_held"] += 1
            T_remaining = max(0.0, (position["target_dte"] - position["bars_held"]) / 365.0)
            position["current_value"] = _compute_current_spread_value(
                position, S, iv, T_remaining, r
            )
            ns = _build_options_ns(row, capital, position)

            # Stop loss check
            pnl_pct = ns["position_pnl_pct"]
            if pnl_pct <= -spec.stop_loss_pct:
                trade = _close_spread(
                    position, row, i, S, iv, r, "stop_signal",
                    commission, slippage_pct, run_id
                )
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

            # Profit target check
            if pnl_pct >= spec.profit_target_pct:
                trade = _close_spread(
                    position, row, i, S, iv, r, "exit_signal",
                    commission, slippage_pct, run_id
                )
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

            # Time stop
            if position["bars_held"] >= spec.max_holding_bars or T_remaining <= 0:
                trade = _close_spread(
                    position, row, i, S, iv, r, "max_holding",
                    commission, slippage_pct, run_id
                )
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

            # Check user-defined exit/stop conditions too.
            # Guard required: _eval_conditions([]) returns True (vacuous truth),
            # so an empty list would force exit every bar.
            if spec.exit_conditions and _eval_conditions(spec.exit_conditions, ns):
                trade = _close_spread(
                    position, row, i, S, iv, r, "exit_signal",
                    commission, slippage_pct, run_id
                )
                trades.append(trade)
                capital += trade.pnl
                position = None
                continue

        # ── Entry ─────────────────────────────────────────────────────────
        if position is None:
            if not _eval_conditions(spec.entry_conditions, ns):
                continue

            T_entry = spec.target_dte / 365.0
            entry_data = _open_spread(spec, S, iv, T_entry, r)
            if entry_data is None:
                logger.debug("Bar %d: could not price spread (S=%.2f iv=%.2f)", i, S, iv)
                continue

            entry_premium = entry_data["premium"] * (1 - slippage_pct)
            if entry_premium <= 0:
                continue

            # Size: risk per_trade_risk_pct of capital on max loss
            spread_width = entry_data["spread_width"]
            max_loss_per_share = spread_width - entry_premium
            if max_loss_per_share <= 0:
                continue

            risk_dollars = capital * spec.per_trade_risk_pct
            contracts = max(1.0, risk_dollars / (max_loss_per_share * 100))

            position = {
                "entry_bar": i,
                "entry_date": row.get("timestamp", row.name),
                "entry_premium": entry_premium,
                "current_value": entry_data["premium"],
                "contracts": contracts,
                "spread_type": spec.spread_type,
                "short_strike": entry_data["short_strike"],
                "long_strike": entry_data["long_strike"],
                "target_dte": spec.target_dte,
                "bars_held": 0,
                # iron condor extras
                "call_short_strike": entry_data.get("call_short_strike"),
                "call_long_strike": entry_data.get("call_long_strike"),
            }

    # Close any open position at end of data
    if position is not None and not df.empty:
        last_row = df.iloc[-1]
        S_last = float(last_row.get("close", 0))
        iv_last = float(last_row.get("current_iv") or 0.2)
        T_rem = max(0.0, (position["target_dte"] - position["bars_held"]) / 365.0)
        position["current_value"] = _compute_current_spread_value(
            position, S_last, iv_last, T_rem, r
        )
        trade = _close_spread(
            position, last_row, len(df) - 1, S_last, iv_last, r,
            "end_of_data", commission, slippage_pct, run_id
        )
        trades.append(trade)

    return trades


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_spread(
    spec: OptionsSpreadSpec,
    S: float,
    iv: float,
    T: float,
    r: float,
) -> Optional[dict]:
    """
    Compute strikes and entry premium for the spread type.
    Returns dict with premium, spread_width, short_strike, long_strike
    (and call_* fields for iron condor), or None if pricing fails.
    """
    stype = spec.spread_type

    if stype in ("short_put_spread", "short_call_spread"):
        is_put = (stype == "short_put_spread")
        short_strike = _strike_from_delta(S, iv, T, r, spec.short_delta, is_put)
        long_strike  = _strike_from_delta(S, iv, T, r, spec.long_delta,  is_put)
        premium = _spread_value(S, iv, T, r, short_strike, long_strike, is_put)
        spread_width = abs(short_strike - long_strike)
        if premium <= 0 or spread_width <= 0:
            return None
        return {
            "premium": premium,
            "spread_width": spread_width,
            "short_strike": short_strike,
            "long_strike": long_strike,
        }

    if stype == "iron_condor":
        # Put side
        p_short = _strike_from_delta(S, iv, T, r, spec.short_delta, is_put=True)
        p_long  = _strike_from_delta(S, iv, T, r, spec.long_delta,  is_put=True)
        # Call side
        c_short = _strike_from_delta(S, iv, T, r, spec.short_delta, is_put=False)
        c_long  = _strike_from_delta(S, iv, T, r, spec.long_delta,  is_put=False)

        put_prem  = _spread_value(S, iv, T, r, p_short, p_long, is_put_spread=True)
        call_prem = _spread_value(S, iv, T, r, c_short, c_long, is_put_spread=False)
        premium = put_prem + call_prem
        spread_width = max(abs(p_short - p_long), abs(c_long - c_short))

        if premium <= 0 or spread_width <= 0:
            return None
        return {
            "premium": premium,
            "spread_width": spread_width,
            "short_strike": p_short,
            "long_strike": p_long,
            "call_short_strike": c_short,
            "call_long_strike": c_long,
        }

    raise ValueError(f"Unknown spread_type: {stype}")


def _compute_current_spread_value(
    position: dict,
    S: float,
    iv: float,
    T: float,
    r: float,
) -> float:
    """Re-price the open spread at current bar."""
    stype = position["spread_type"]
    if stype == "iron_condor":
        return _condor_value(
            S, iv, T, r,
            position["short_strike"], position["long_strike"],
            position["call_short_strike"], position["call_long_strike"],
        )
    is_put = (stype == "short_put_spread")
    return _spread_value(S, iv, T, r,
                         position["short_strike"], position["long_strike"],
                         is_put)


def _close_spread(
    position: dict,
    row: pd.Series,
    bar_index: int,
    S: float,
    iv: float,
    r: float,
    reason: str,
    commission: float,
    slippage_pct: float,
    run_id: str,
) -> BacktestTrade:
    """Create a BacktestTrade for a closed spread position."""
    contracts = position["contracts"]
    shares = contracts * 100  # each contract = 100 shares equivalent

    entry_premium = position["entry_premium"]
    close_premium = position["current_value"] * (1 + slippage_pct)  # buy back with slippage

    gross_pnl = (entry_premium - close_premium) * shares
    total_commission = commission * 2 * contracts  # entry + exit, per contract
    net_pnl = gross_pnl - total_commission

    entry_date = position["entry_date"]
    exit_date = row.get("timestamp", row.name)
    if hasattr(entry_date, "date"):
        entry_date = entry_date.date()
    if hasattr(exit_date, "date"):
        exit_date = exit_date.date()

    pnl_pct = (entry_premium - close_premium) / entry_premium if entry_premium > 0 else 0.0

    return BacktestTrade(
        run_id=run_id,
        symbol=str(row.get("symbol", "UNKNOWN")),
        entry_bar=position["entry_bar"],
        exit_bar=bar_index,
        entry_date=entry_date,
        exit_date=exit_date,
        entry_price=entry_premium,
        exit_price=close_premium,
        shares=shares,
        direction="short",
        pnl=net_pnl,
        pnl_pct=pnl_pct,
        bars_held=position["bars_held"],
        exit_reason=reason,
        commission=total_commission,
        slippage=close_premium * shares * slippage_pct,
    )
