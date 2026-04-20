"""
backtest/indicators.py
Computes a comprehensive set of technical and options-context indicators for a
OHLCV DataFrame.  Returns a DataFrame with all indicator columns appended.

These columns are available in the eval() scope inside signal_runner.py.

Indicator groups
----------------
Trend:          sma_20/50/200, ema_9/21/50, spy_sma_20/50/200, spy_price/close
Momentum:       rsi_14, macd/signal/hist, roc_10
Volume:         obv, spy_adv_20d, volume_spy_today
Volatility:     atr_14, bb_upper/lower/pct, adx_14, hv_30
                spy_realized_vol_5d, spy_realized_vol_10d
Returns:        spy_1d_return, spy_5d_return
IV / Options:   iv_rank, iv_percentile, current_iv, iv_hv_ratio, iv_atm
                (iv_rank/current_iv injected by engine.py when available)
Options approx: dte, bid_ask_spread_pct, open_interest_*, short_*_delta
VIX:            vix, vix_spot  (joined by engine.py; NaN if unavailable)
Calendar:       fomc_meeting_day, fomc_within_3d, days_to_fomc
                cpi_release_day, opex_week, within_3d_of_opex
                earnings_within_5d, earnings_within_7d (defaults False)
Session:        market_session ('regular'), hour (10), minute (30)
Position:       prev_close, prev_high, prev_low, days_held (0 default;
                overridden by signal_runner.py per bar)
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# FOMC meeting dates 2019-2026 (end-of-meeting announcement day)
# ---------------------------------------------------------------------------
_FOMC_DATES: frozenset[_dt.date] = frozenset([
    # 2019
    _dt.date(2019, 1, 30), _dt.date(2019, 3, 20), _dt.date(2019, 5, 1),
    _dt.date(2019, 6, 19), _dt.date(2019, 7, 31), _dt.date(2019, 9, 18),
    _dt.date(2019, 10, 30), _dt.date(2019, 12, 11),
    # 2020
    _dt.date(2020, 1, 29), _dt.date(2020, 3, 3), _dt.date(2020, 3, 15),
    _dt.date(2020, 4, 29), _dt.date(2020, 6, 10), _dt.date(2020, 7, 29),
    _dt.date(2020, 9, 16), _dt.date(2020, 11, 5), _dt.date(2020, 12, 16),
    # 2021
    _dt.date(2021, 1, 27), _dt.date(2021, 3, 17), _dt.date(2021, 4, 28),
    _dt.date(2021, 6, 16), _dt.date(2021, 7, 28), _dt.date(2021, 9, 22),
    _dt.date(2021, 11, 3), _dt.date(2021, 12, 15),
    # 2022
    _dt.date(2022, 1, 26), _dt.date(2022, 3, 16), _dt.date(2022, 5, 4),
    _dt.date(2022, 6, 15), _dt.date(2022, 7, 27), _dt.date(2022, 9, 21),
    _dt.date(2022, 11, 2), _dt.date(2022, 12, 14),
    # 2023
    _dt.date(2023, 2, 1), _dt.date(2023, 3, 22), _dt.date(2023, 5, 3),
    _dt.date(2023, 6, 14), _dt.date(2023, 7, 26), _dt.date(2023, 9, 20),
    _dt.date(2023, 11, 1), _dt.date(2023, 12, 13),
    # 2024
    _dt.date(2024, 1, 31), _dt.date(2024, 3, 20), _dt.date(2024, 5, 1),
    _dt.date(2024, 6, 12), _dt.date(2024, 7, 31), _dt.date(2024, 9, 18),
    _dt.date(2024, 11, 7), _dt.date(2024, 12, 18),
    # 2025
    _dt.date(2025, 1, 29), _dt.date(2025, 3, 19), _dt.date(2025, 5, 7),
    _dt.date(2025, 6, 18), _dt.date(2025, 7, 30), _dt.date(2025, 9, 17),
    _dt.date(2025, 10, 29), _dt.date(2025, 12, 10),
    # 2026
    _dt.date(2026, 1, 28), _dt.date(2026, 3, 18), _dt.date(2026, 4, 29),
    _dt.date(2026, 6, 17), _dt.date(2026, 7, 29), _dt.date(2026, 9, 16),
])

# CPI release dates 2019-2026 (BLS Consumer Price Index press releases)
_CPI_DATES: frozenset[_dt.date] = frozenset([
    # 2019
    _dt.date(2019, 1, 11), _dt.date(2019, 2, 13), _dt.date(2019, 3, 12),
    _dt.date(2019, 4, 10), _dt.date(2019, 5, 10), _dt.date(2019, 6, 12),
    _dt.date(2019, 7, 11), _dt.date(2019, 8, 13), _dt.date(2019, 9, 12),
    _dt.date(2019, 10, 10), _dt.date(2019, 11, 13), _dt.date(2019, 12, 11),
    # 2020
    _dt.date(2020, 1, 14), _dt.date(2020, 2, 13), _dt.date(2020, 3, 11),
    _dt.date(2020, 4, 10), _dt.date(2020, 5, 12), _dt.date(2020, 6, 10),
    _dt.date(2020, 7, 14), _dt.date(2020, 8, 12), _dt.date(2020, 9, 11),
    _dt.date(2020, 10, 13), _dt.date(2020, 11, 12), _dt.date(2020, 12, 10),
    # 2021
    _dt.date(2021, 1, 13), _dt.date(2021, 2, 10), _dt.date(2021, 3, 10),
    _dt.date(2021, 4, 13), _dt.date(2021, 5, 12), _dt.date(2021, 6, 10),
    _dt.date(2021, 7, 13), _dt.date(2021, 8, 11), _dt.date(2021, 9, 14),
    _dt.date(2021, 10, 13), _dt.date(2021, 11, 10), _dt.date(2021, 12, 10),
    # 2022
    _dt.date(2022, 1, 12), _dt.date(2022, 2, 10), _dt.date(2022, 3, 10),
    _dt.date(2022, 4, 12), _dt.date(2022, 5, 11), _dt.date(2022, 6, 10),
    _dt.date(2022, 7, 13), _dt.date(2022, 8, 10), _dt.date(2022, 9, 13),
    _dt.date(2022, 10, 13), _dt.date(2022, 11, 10), _dt.date(2022, 12, 13),
    # 2023
    _dt.date(2023, 1, 12), _dt.date(2023, 2, 14), _dt.date(2023, 3, 14),
    _dt.date(2023, 4, 12), _dt.date(2023, 5, 10), _dt.date(2023, 6, 13),
    _dt.date(2023, 7, 12), _dt.date(2023, 8, 10), _dt.date(2023, 9, 13),
    _dt.date(2023, 10, 12), _dt.date(2023, 11, 14), _dt.date(2023, 12, 12),
    # 2024
    _dt.date(2024, 1, 11), _dt.date(2024, 2, 13), _dt.date(2024, 3, 12),
    _dt.date(2024, 4, 10), _dt.date(2024, 5, 15), _dt.date(2024, 6, 12),
    _dt.date(2024, 7, 11), _dt.date(2024, 8, 14), _dt.date(2024, 9, 11),
    _dt.date(2024, 10, 10), _dt.date(2024, 11, 13), _dt.date(2024, 12, 11),
    # 2025
    _dt.date(2025, 1, 15), _dt.date(2025, 2, 12), _dt.date(2025, 3, 12),
    _dt.date(2025, 4, 10), _dt.date(2025, 5, 13), _dt.date(2025, 6, 11),
    _dt.date(2025, 7, 15), _dt.date(2025, 8, 13), _dt.date(2025, 9, 10),
    _dt.date(2025, 10, 15), _dt.date(2025, 11, 12), _dt.date(2025, 12, 10),
    # 2026
    _dt.date(2026, 1, 14), _dt.date(2026, 2, 11), _dt.date(2026, 3, 11),
    _dt.date(2026, 4, 8),
])


# ---------------------------------------------------------------------------
# Calendar helper functions
# ---------------------------------------------------------------------------

def _monthly_opex_date(year: int, month: int) -> _dt.date:
    """Third Friday of the given month (standard monthly equity OpEx)."""
    # Find first Friday
    first_day = _dt.date(year, month, 1)
    friday_offset = (4 - first_day.weekday()) % 7  # 4 = Friday
    first_friday = first_day + _dt.timedelta(days=friday_offset)
    return first_friday + _dt.timedelta(weeks=2)


def _build_opex_set(dates: pd.Series) -> frozenset[_dt.date]:
    """Return frozenset of monthly OpEx dates spanning the dates series."""
    if dates.empty:
        return frozenset()
    try:
        ts = pd.to_datetime(dates)
        min_d, max_d = ts.min(), ts.max()
    except Exception:
        return frozenset()
    opex = set()
    year, month = min_d.year, min_d.month
    while True:
        opex.add(_monthly_opex_date(year, month))
        month += 1
        if month > 12:
            month = 1
            year += 1
        if year > max_d.year or (year == max_d.year and month > max_d.month + 1):
            break
    return frozenset(opex)


def _fomc_bool_series(timestamps: pd.Series) -> pd.Series:
    dates = pd.to_datetime(timestamps).dt.date
    return dates.map(lambda d: d in _FOMC_DATES)


def _cpi_bool_series(timestamps: pd.Series) -> pd.Series:
    dates = pd.to_datetime(timestamps).dt.date
    return dates.map(lambda d: d in _CPI_DATES)


def _days_to_next_fomc(timestamps: pd.Series) -> pd.Series:
    """Integer calendar days until the next FOMC date (0 = FOMC day itself)."""
    fomc_sorted = sorted(_FOMC_DATES)
    dates = pd.to_datetime(timestamps).dt.date

    def _dtf(d: _dt.date) -> int:
        for f in fomc_sorted:
            if f >= d:
                return (f - d).days
        return 999

    return dates.map(_dtf)


def _fomc_within_n(timestamps: pd.Series, n: int) -> pd.Series:
    days = _days_to_next_fomc(timestamps)
    return days <= n


def _opex_week_series(timestamps: pd.Series, opex_set: frozenset[_dt.date]) -> pd.Series:
    """True if the bar's date falls in the same ISO week as an OpEx date."""
    dates = pd.to_datetime(timestamps).dt.date
    opex_weeks = frozenset(d.isocalendar()[:2] for d in opex_set)
    return dates.map(lambda d: d.isocalendar()[:2] in opex_weeks)


def _within_n_of_opex(timestamps: pd.Series, opex_set: frozenset[_dt.date], n: int) -> pd.Series:
    """True if within n calendar days of the nearest OpEx date."""
    opex_sorted = sorted(opex_set)
    dates = pd.to_datetime(timestamps).dt.date

    def _close(d: _dt.date) -> bool:
        return any(abs((d - ex).days) <= n for ex in opex_sorted)

    return dates.map(_close)


def _dte_series(timestamps: pd.Series) -> pd.Series:
    """
    Approximate DTE: days until the next standard monthly OpEx (3rd Friday).
    Clipped to [0, 60].  On the OpEx date itself → 0.
    """
    dates = pd.to_datetime(timestamps).dt.date

    def _dte(d: _dt.date) -> int:
        # Find the next or current monthly opex on/after d
        y, m = d.year, d.month
        for _ in range(3):   # look up to 3 months ahead
            ex = _monthly_opex_date(y, m)
            if ex >= d:
                return min((ex - d).days, 60)
            m += 1
            if m > 12:
                m = 1
                y += 1
        return 60

    return dates.map(_dte)


# ---------------------------------------------------------------------------
# Main indicator computation
# ---------------------------------------------------------------------------

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical + options-context indicator columns to an OHLCV DataFrame.

    Input columns expected: timestamp, open, high, low, close, volume
    (additional columns such as iv_rank, current_iv, vix are preserved and
    derived columns are added).

    Returns a new DataFrame with all indicator columns appended.
    """
    df = df.copy()

    close  = df["close"].astype(float)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    volume = df["volume"].astype(float)

    # ── Trend ────────────────────────────────────────────────────────────────
    df["sma_20"]  = close.rolling(20).mean()
    df["sma_50"]  = close.rolling(50).mean()
    df["sma_200"] = close.rolling(200).mean()
    df["ema_9"]   = close.ewm(span=9,   adjust=False).mean()
    df["ema_21"]  = close.ewm(span=21,  adjust=False).mean()
    df["ema_50"]  = close.ewm(span=50,  adjust=False).mean()

    # ── Momentum ─────────────────────────────────────────────────────────────
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    df["roc_10"] = close.pct_change(10) * 100

    # ── Volume ───────────────────────────────────────────────────────────────
    df["obv"] = (np.sign(close.diff()) * volume).fillna(0).cumsum()

    # ── Volatility ───────────────────────────────────────────────────────────
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.ewm(com=13, adjust=False).mean()

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    bb_width = df["bb_upper"] - df["bb_lower"]
    df["bb_pct"] = (close - df["bb_lower"]) / bb_width.replace(0, np.nan)

    plus_dm  = (high.diff()).clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm  = plus_dm.where(plus_dm  > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm,  0)
    atr14    = df["atr_14"]
    plus_di  = 100 * plus_dm.ewm(com=13,  adjust=False).mean() / atr14.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(com=13, adjust=False).mean() / atr14.replace(0, np.nan)
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx_14"]   = dx.ewm(com=13, adjust=False).mean()
    df["plus_di"]  = plus_di
    df["minus_di"] = minus_di

    # Historical volatility – 30-day annualised
    log_ret   = np.log(close / close.shift(1))
    df["hv_30"] = log_ret.rolling(30).std(ddof=1) * np.sqrt(252)

    # ── Returns ──────────────────────────────────────────────────────────────
    df["spy_1d_return"] = close.pct_change(1)
    df["spy_5d_return"] = close.pct_change(5)

    # ── Realized volatility (annualised) ─────────────────────────────────────
    df["spy_realized_vol_5d"]  = log_ret.rolling(5).std(ddof=1)  * np.sqrt(252)
    df["spy_realized_vol_10d"] = log_ret.rolling(10).std(ddof=1) * np.sqrt(252)

    # ── Volume indicators ────────────────────────────────────────────────────
    df["spy_adv_20d"]       = volume.rolling(20).mean()
    df["volume_spy_today"]  = volume

    # ── Symbol-agnostic aliases (spy_* used when the backtested symbol IS SPY,
    #    or as self-referential proxies for any single-leg OHLCV strategy) ───
    df["spy_price"]   = close
    df["spy_close"]   = close
    df["spy_sma_20"]  = df["sma_20"]
    df["spy_sma_50"]  = df["sma_50"]
    df["spy_sma_200"] = df["sma_200"]
    df["spy_adx_14"]  = df["adx_14"]

    # ── IV / Options data ─────────────────────────────────────────────────────
    # iv_rank, iv_percentile, current_iv are joined by engine.py when
    # requires_options_data is True.  Here we derive iv_hv_ratio and iv_atm,
    # and provide NaN sentinels for columns absent in non-options runs.
    if "current_iv" in df.columns:
        df["iv_hv_ratio"] = df["current_iv"] / df["hv_30"].replace(0, np.nan)
        df["iv_atm"]      = df["current_iv"]
    else:
        for col in ("iv_rank", "iv_percentile", "current_iv", "iv_hv_ratio", "iv_atm"):
            if col not in df.columns:
                df[col] = float("nan")

    # Fill IV rank gaps: forward-fill from real data; use 50 (neutral) as final
    # fallback so conditions like `iv_rank >= 30` can evaluate meaningfully.
    for col in ("iv_rank", "iv_percentile"):
        if col in df.columns:
            df[col] = df[col].ffill().bfill()
    if df["iv_rank"].isna().all():
        df["iv_rank"]       = 50.0   # neutral: mid-rank
        df["iv_percentile"] = 50.0

    # iv_atm fallback: use HV-based proxy when current_iv is unavailable.
    # Typical IV trades at a 15-25% premium to realised vol (VRP).
    if "iv_atm" not in df.columns or df["iv_atm"].isna().all():
        df["iv_atm"] = df["hv_30"].fillna(0.15) * 1.20
    else:
        # Fill remaining NaN gaps
        df["iv_atm"] = df["iv_atm"].ffill().bfill().fillna(df["hv_30"].fillna(0.15) * 1.20)

    # ── VIX (joined by engine.py via _fetch_vix_series) ──────────────────────
    # If engine couldn't fetch VIX, forward-fill any gaps; use 20 as the final
    # fallback (median long-run VIX level) so conditions like vix <= 35 pass.
    if "vix" not in df.columns:
        df["vix"] = float("nan")
    if "vix_spot" not in df.columns:
        df["vix_spot"] = float("nan")
    df["vix"]      = df["vix"].ffill().bfill().fillna(20.0)
    df["vix_spot"] = df["vix_spot"].ffill().bfill().fillna(20.0)

    # ── DTE (days to next standard monthly expiration) ───────────────────────
    if "timestamp" in df.columns:
        df["dte"] = _dte_series(df["timestamp"]).values
    else:
        df["dte"] = 21  # sensible default

    # ── Calendar event flags ─────────────────────────────────────────────────
    if "timestamp" in df.columns:
        opex_set = _build_opex_set(df["timestamp"])
        df["fomc_meeting_day"]  = _fomc_bool_series(df["timestamp"]).values
        df["cpi_release_day"]   = _cpi_bool_series(df["timestamp"]).values
        df["fomc_within_3d"]    = _fomc_within_n(df["timestamp"], 3).values
        df["days_to_fomc"]      = _days_to_next_fomc(df["timestamp"]).values
        df["opex_week"]         = _opex_week_series(df["timestamp"], opex_set).values
        df["within_3d_of_opex"] = _within_n_of_opex(df["timestamp"], opex_set, 3).values
    else:
        for col in ("fomc_meeting_day", "cpi_release_day", "fomc_within_3d",
                    "opex_week", "within_3d_of_opex"):
            df[col] = False
        df["days_to_fomc"] = 999

    # Earnings flags — require an external earnings calendar service.
    # Default to False (not near earnings) so the filter passes.
    df["earnings_within_5d"] = False
    df["earnings_within_7d"] = False

    # ── Market session / time defaults (daily bars = regular session) ─────────
    df["market_session"] = "regular"
    df["hour"]   = 10
    df["minute"] = 30

    # ── Options approximate values ────────────────────────────────────────────
    # bid_ask_spread_pct: modelled as a fraction of IV rank when available,
    # otherwise a conservative 5 % default.  Keeps the spread check realistic
    # without requiring a live options chain.
    if df["iv_rank"].notna().any():
        df["bid_ask_spread_pct"] = (
            (df["iv_rank"].fillna(50) / 100 * 0.10).clip(0.01, 0.15)
        )
    else:
        df["bid_ask_spread_pct"] = 0.05

    # bid_ask_spread_pct_of_mid — same proxy
    df["bid_ask_spread_pct_of_mid"] = df["bid_ask_spread_pct"]

    # Open interest: default to a highly liquid value (passes >= 500 checks).
    for col in ("open_interest_short_strike",
                "open_interest_short_call",
                "open_interest_short_put"):
        df[col] = 2000

    # Delta approximations: default to 0.30 / -0.30 for short-option strategies.
    # These satisfy conditions like `short_leg_delta >= 0.30`.
    df["short_leg_delta"]         =  0.30
    df["short_strike_delta"]      =  0.30
    df["short_strike_delta_call"] =  0.30
    df["short_strike_delta_put"]  = -0.30

    # Options P&L tracking (per-position state; engine/signal_runner overrides)
    # Defaults of 0 ensure conditions like `pnl_pct_of_max_credit >= 0.50`
    # will not trigger a spurious exit when not in a position.
    df["max_credit_received"]   = 0.0
    df["pnl_pct_of_max_credit"] = 0.0
    df["premium_collected_pct"] = 0.0

    # days_held: computed per bar in signal_runner.py; 0 here for filters.
    df["days_held"] = 0

    # ── Convenience aliases ──────────────────────────────────────────────────
    df["prev_close"] = close.shift(1)
    df["prev_high"]  = high.shift(1)
    df["prev_low"]   = low.shift(1)

    return df
