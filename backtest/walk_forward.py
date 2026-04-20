"""
backtest/walk_forward.py
Walk-forward validation: splits the full date range into N windows,
runs IS backtest + OOS backtest for each, and reports efficiency.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from backtest.engine import BacktestEngine
from backtest.models import StrategySpec, WalkForwardReport, WalkForwardWindow

logger = logging.getLogger(__name__)

WALK_FORWARD_EFFICIENCY_THRESHOLD = 0.70


def run_walk_forward(
    engine: BacktestEngine,
    spec: StrategySpec,
    symbol: str,
    start_date: date,
    end_date: date,
    n_windows: int = 3,
    is_ratio: float = 0.70,
) -> WalkForwardReport:
    """
    Run walk-forward validation.

    The full range is split into n_windows rolling blocks. Each block is
    further split into IS (training) and OOS (test) at is_ratio.

    Args:
        engine: BacktestEngine instance.
        spec: Strategy specification.
        symbol: Ticker symbol.
        start_date: Start of full date range.
        end_date: End of full date range.
        n_windows: Number of walk-forward windows.
        is_ratio: Fraction of each window used for in-sample training.

    Returns:
        WalkForwardReport with efficiency statistics.
    """
    total_days = (end_date - start_date).days
    window_days = total_days // n_windows

    windows: list[WalkForwardWindow] = []

    for i in range(n_windows):
        win_start = start_date + timedelta(days=i * window_days)
        win_end = win_start + timedelta(days=window_days - 1)
        if i == n_windows - 1:
            win_end = end_date  # ensure last window reaches end

        split_days = int(window_days * is_ratio)
        is_start = win_start
        is_end = win_start + timedelta(days=split_days - 1)
        oos_start = is_end + timedelta(days=1)
        oos_end = win_end

        if oos_start >= oos_end:
            logger.warning("Window %d: OOS period too short, skipping", i)
            continue

        logger.info("Window %d: IS %s→%s | OOS %s→%s", i, is_start, is_end, oos_start, oos_end)

        try:
            is_report = engine.run(spec, symbol, is_start, is_end)
            oos_report = engine.run(spec, symbol, oos_start, oos_end)
        except Exception as exc:
            logger.warning("Window %d failed: %s", i, exc)
            continue

        is_sharpe = is_report.metrics.sharpe_ratio
        oos_sharpe = oos_report.metrics.sharpe_ratio
        efficiency = (oos_sharpe / is_sharpe) if is_sharpe and is_sharpe > 0 else 0.0

        windows.append(WalkForwardWindow(
            window_index=i,
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            is_run_id=is_report.run.run_id,
            oos_run_id=oos_report.run.run_id,
            is_sharpe=round(is_sharpe, 4),
            oos_sharpe=round(oos_sharpe, 4),
            efficiency=round(efficiency, 4),
        ))

    avg_efficiency = (
        sum(w.efficiency for w in windows) / len(windows) if windows else 0.0
    )
    avg_oos_sharpe = (
        sum(w.oos_sharpe for w in windows) / len(windows) if windows else 0.0
    )

    return WalkForwardReport(
        strategy_name=spec.name,
        symbol=symbol.upper(),
        windows=windows,
        avg_efficiency=round(avg_efficiency, 4),
        avg_oos_sharpe=round(avg_oos_sharpe, 4),
        passed=avg_efficiency >= WALK_FORWARD_EFFICIENCY_THRESHOLD,
    )
