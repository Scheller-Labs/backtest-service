"""
backtest/engine.py
Core backtesting orchestrator. Fetches OHLCV from market-data-service,
runs signal evaluation, computes metrics, and persists results.
"""

from __future__ import annotations

import json
import logging
import subprocess
import uuid
from datetime import date, datetime
from typing import Optional

import pandas as pd

from backtest.config import Settings
from backtest.indicators import compute_indicators
from backtest.metrics import check_thresholds, compute_metrics
from backtest.models import BacktestReport, BacktestRun, StrategySpec
from backtest.signal_runner import run_signals
from backtest.storage.results_store import ResultsStore

logger = logging.getLogger(__name__)

# Keywords in condition strings that indicate IV / options data is needed.
_IV_KEYWORDS = frozenset(["iv_rank", "iv_percentile", "current_iv", "iv_hv_ratio", "iv_atm"])


def _spec_needs_iv(spec: "StrategySpec") -> bool:
    """Return True if any condition expression references an IV indicator."""
    all_conds = (
        spec.entry_conditions
        + spec.exit_conditions
        + spec.stop_conditions
        + spec.filter_conditions
    )
    text = " ".join(all_conds)
    return any(kw in text for kw in _IV_KEYWORDS)


class BacktestEngine:
    def __init__(self, settings: Settings, store: ResultsStore):
        self.settings = settings
        self.store = store

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        spec: StrategySpec,
        symbol: str,
        start_date: date,
        end_date: date,
        commission: Optional[float] = None,
        slippage_pct: Optional[float] = None,
        initial_capital: Optional[float] = None,
    ) -> BacktestReport:
        """
        Execute a full backtest for a strategy + symbol + date range.
        Fetches OHLCV via market-data CLI, runs signals, computes metrics,
        persists to storage, and returns a BacktestReport.
        """
        commission = commission or self.settings.default_commission
        slippage_pct = slippage_pct or self.settings.default_slippage
        initial_capital = initial_capital or self.settings.initial_capital

        run = BacktestRun(
            run_id=str(uuid.uuid4()),
            strategy_name=spec.name,
            strategy_version=spec.version,
            symbol=symbol.upper(),
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            commission_per_contract=commission,
            slippage_pct=slippage_pct,
            status="running",
        )
        self.store.save_run(run)

        try:
            # 1. Fetch OHLCV
            df = self._fetch_ohlcv(symbol, start_date, end_date)
            if df.empty:
                raise ValueError(f"No OHLCV data returned for {symbol} {start_date}→{end_date}")
            logger.info("[%s] %d bars fetched for %s", run.run_id, len(df), symbol)

            # 1b. Auto-detect whether IV / options data is needed
            needs_iv = spec.requires_options_data or _spec_needs_iv(spec)

            # 1c. Join IV rank history when needed (soft-fail: log warning, continue)
            if needs_iv:
                iv_df = self._fetch_iv_rank_series(symbol, start_date, end_date)
                if iv_df.empty:
                    logger.warning(
                        "[%s] IV rank history unavailable for %s — iv_rank will be NaN. "
                        "Run: market-data iv-rank-backfill --symbol %s --start %s --end %s",
                        run.run_id, symbol, symbol, start_date, end_date,
                    )
                else:
                    df = self._join_iv_rank(df, iv_df)
                    n_iv = int(df["iv_rank"].notna().sum())
                    logger.info("[%s] IV rank joined: %d/%d bars have IV data",
                                run.run_id, n_iv, len(df))

            # 1d. Always join VIX (soft-fail: columns left as NaN if unavailable)
            vix_df = self._fetch_vix_series(start_date, end_date)
            if not vix_df.empty:
                df = self._join_vix(df, vix_df)
                logger.info("[%s] VIX joined: %d/%d bars",
                            run.run_id, int(df["vix"].notna().sum()), len(df))
            else:
                logger.warning("[%s] VIX data unavailable — vix/vix_spot will be NaN", run.run_id)

            # 2. Compute indicators (hv_30 + iv_hv_ratio added here)
            df = compute_indicators(df)

            # 3. Run signal simulation
            trades = run_signals(df, spec, run.run_id, initial_capital, commission, slippage_pct)
            logger.info("[%s] %d trades generated", run.run_id, len(trades))

            if trades:
                self.store.save_trades(trades)

            # 4. Compute metrics
            metrics = compute_metrics(run.run_id, trades, initial_capital)

            # 5. Check thresholds
            failures = check_thresholds(metrics)
            passed = len(failures) == 0

            # 6. Persist metrics
            self.store.save_metrics(metrics)

            # 7. Mark run complete
            run.status = "complete"
            run.completed_at = datetime.utcnow()
            self.store.update_run(run)

            return BacktestReport(
                run=run,
                metrics=metrics,
                trade_count=len(trades),
                passed=passed,
                failures=failures,
            )

        except Exception as exc:
            logger.exception("[%s] Backtest failed: %s", run.run_id, exc)
            run.status = "failed"
            run.error_message = str(exc)
            run.completed_at = datetime.utcnow()
            self.store.update_run(run)
            raise

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _fetch_iv_rank_series(
        self, symbol: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        """
        Fetch the stored IV rank time series from the market-data CLI.

        Calls `market-data iv-rank --symbol X --days N` where N covers the full
        backtest date range plus a 60-day buffer (so the rank computation at the
        start of the backtest has enough history).

        Returns a DataFrame indexed by date with columns:
          iv_rank, iv_percentile, current_iv
        Returns an empty DataFrame if no IV history is available.
        """
        days_needed = (end_date - start_date).days + 60
        cmd = [
            self.settings.market_data_cmd, "iv-rank",
            "--symbol", symbol.upper(),
            "--days", str(days_needed),
        ]
        logger.debug("Fetching IV rank series: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            logger.warning(
                "market-data iv-rank failed (exit %d): %s",
                result.returncode, result.stderr[:200],
            )
            return pd.DataFrame()

        payload = json.loads(result.stdout)
        data = payload.get("data", [])
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        if "recorded_at" not in df.columns:
            return pd.DataFrame()

        df["_date"] = pd.to_datetime(df["recorded_at"]).dt.date
        df = df.set_index("_date")

        cols = [c for c in ("iv_rank", "iv_percentile", "current_iv") if c in df.columns]
        return df[cols].copy() if cols else pd.DataFrame()

    def _join_iv_rank(self, ohlcv_df: pd.DataFrame, iv_df: pd.DataFrame) -> pd.DataFrame:
        """
        Left-join IV rank data onto the OHLCV DataFrame by date.

        Adds iv_rank, iv_percentile, and current_iv columns. Forward-fills any
        gaps (weekends, holidays where options data was not available) so every
        bar has an IV value when signal conditions are evaluated.
        """
        df = ohlcv_df.copy()
        df["_date"] = pd.to_datetime(df["timestamp"]).dt.date

        df = df.merge(
            iv_df.reset_index(),
            left_on="_date",
            right_on="_date",
            how="left",
        )
        df = df.drop(columns=["_date"])

        # Forward-fill: carry last known IV rank into gaps (weekends, holidays)
        for col in ("iv_rank", "iv_percentile", "current_iv"):
            if col in df.columns:
                df[col] = df[col].ffill()

        return df

    def _fetch_vix_series(self, start_date: date, end_date: date) -> pd.DataFrame:
        """
        Fetch daily VIX close prices directly via yfinance (^VIX).

        Returns a DataFrame indexed by date with columns: vix, vix_spot.
        Returns an empty DataFrame if yfinance is unavailable.
        """
        try:
            import yfinance as yf
            from datetime import timedelta
            # yfinance end is exclusive
            hist = yf.download(
                "^VIX",
                start=str(start_date),
                end=str(end_date + timedelta(days=1)),
                auto_adjust=False,
                progress=False,
            )
            if hist.empty:
                return pd.DataFrame()

            # Handle multi-level columns (yfinance uses (Price, Ticker) MultiIndex)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [c[0].lower() for c in hist.columns]
            else:
                hist.columns = [c.lower() for c in hist.columns]

            hist = hist.reset_index()
            # Index column is "Date" (capital D) after reset_index
            date_col = next((c for c in hist.columns if c.lower() == "date"), None)
            if date_col is None:
                return pd.DataFrame()
            hist["_date"] = pd.to_datetime(hist[date_col]).dt.date
            hist = hist.set_index("_date")
            hist["vix"]      = pd.to_numeric(hist["close"], errors="coerce")
            hist["vix_spot"] = hist["vix"]
            return hist[["vix", "vix_spot"]].copy()
        except ImportError:
            logger.warning("yfinance not installed — VIX unavailable. "
                           "Run: pip install yfinance")
            return pd.DataFrame()
        except Exception as exc:
            logger.warning("VIX fetch via yfinance failed: %s", exc)
            return pd.DataFrame()

    def _join_vix(self, ohlcv_df: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
        """Left-join VIX onto the OHLCV DataFrame by date, forward-filling gaps."""
        df = ohlcv_df.copy()
        df["_date"] = pd.to_datetime(df["timestamp"]).dt.date
        df = df.merge(vix_df.reset_index(), left_on="_date", right_on="_date", how="left")
        df = df.drop(columns=["_date"])
        df["vix"]      = df["vix"].ffill()
        df["vix_spot"] = df["vix_spot"].ffill()
        return df

    def _fetch_ohlcv(self, symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Call market-data CLI and parse the JSON response."""
        cmd = [
            self.settings.market_data_cmd, "get",
            "--symbol", symbol.upper(),
            "--type", "ohlcv",
            "--start", str(start_date),
            "--end", str(end_date),
            "--format", "json",
        ]
        logger.debug("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(
                f"market-data CLI failed (exit {result.returncode}):\n{result.stderr}"
            )

        payload = json.loads(result.stdout)
        data = payload.get("data", [])
        schema = payload.get("schema", [])

        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data, columns=schema) if schema else pd.DataFrame(data)

        # Ensure numeric types
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Parse timestamps
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        df = df.sort_values("timestamp").reset_index(drop=True)

        # Add symbol column for signal_runner
        if "symbol" not in df.columns:
            df["symbol"] = symbol.upper()

        return df
