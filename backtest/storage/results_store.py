"""
backtest/storage/results_store.py
SQLite-backed persistence for backtest runs, metrics, and trades.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional

from backtest.models import BacktestMetrics, BacktestRun, BacktestTrade


class ResultsStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    strategy_name TEXT NOT NULL,
                    strategy_version TEXT,
                    symbol TEXT NOT NULL,
                    start_date TEXT,
                    end_date TEXT,
                    initial_capital REAL,
                    commission_per_contract REAL,
                    slippage_pct REAL,
                    created_at TEXT,
                    completed_at TEXT,
                    status TEXT DEFAULT 'pending',
                    error_message TEXT
                );

                CREATE TABLE IF NOT EXISTS backtest_metrics (
                    run_id TEXT PRIMARY KEY,
                    total_trades INTEGER,
                    winning_trades INTEGER,
                    losing_trades INTEGER,
                    win_rate REAL,
                    profit_factor REAL,
                    expectancy_per_trade REAL,
                    avg_win_pct REAL,
                    avg_loss_pct REAL,
                    largest_win REAL,
                    largest_loss REAL,
                    consecutive_losses_max INTEGER,
                    cagr REAL,
                    max_drawdown_pct REAL,
                    max_drawdown_duration_days INTEGER,
                    sharpe_ratio REAL,
                    sortino_ratio REAL,
                    calmar_ratio REAL,
                    recovery_factor REAL,
                    is_sharpe REAL,
                    oos_sharpe REAL,
                    walk_forward_efficiency REAL,
                    is_metrics_json TEXT,
                    oos_metrics_json TEXT
                );

                CREATE TABLE IF NOT EXISTS backtest_trades (
                    trade_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    symbol TEXT,
                    entry_bar INTEGER,
                    exit_bar INTEGER,
                    entry_date TEXT,
                    exit_date TEXT,
                    entry_price REAL,
                    exit_price REAL,
                    shares REAL,
                    direction TEXT,
                    pnl REAL,
                    pnl_pct REAL,
                    bars_held INTEGER,
                    exit_reason TEXT,
                    commission REAL,
                    slippage REAL
                );

                CREATE INDEX IF NOT EXISTS idx_runs_strategy
                    ON backtest_runs(strategy_name, symbol);
                CREATE INDEX IF NOT EXISTS idx_trades_run_id
                    ON backtest_trades(run_id);
            """)

    # ── Runs ──────────────────────────────────────────────────────────────────

    def save_run(self, run: BacktestRun) -> None:
        with self._conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO backtest_runs VALUES (
                    :run_id, :strategy_name, :strategy_version, :symbol,
                    :start_date, :end_date, :initial_capital,
                    :commission_per_contract, :slippage_pct,
                    :created_at, :completed_at, :status, :error_message
                )
            """, {
                "run_id": run.run_id,
                "strategy_name": run.strategy_name,
                "strategy_version": run.strategy_version,
                "symbol": run.symbol,
                "start_date": str(run.start_date),
                "end_date": str(run.end_date),
                "initial_capital": run.initial_capital,
                "commission_per_contract": run.commission_per_contract,
                "slippage_pct": run.slippage_pct,
                "created_at": run.created_at.isoformat() if run.created_at else None,
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
                "status": run.status,
                "error_message": run.error_message,
            })

    def update_run(self, run: BacktestRun) -> None:
        with self._conn() as conn:
            conn.execute("""
                UPDATE backtest_runs
                SET status=:status, completed_at=:completed_at, error_message=:error_message
                WHERE run_id=:run_id
            """, {
                "run_id": run.run_id,
                "status": run.status,
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
                "error_message": run.error_message,
            })

    def get_run(self, run_id: str) -> Optional[BacktestRun]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM backtest_runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return BacktestRun(**dict(row))

    def list_runs(self, symbol: Optional[str] = None, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            if symbol:
                rows = conn.execute(
                    "SELECT * FROM backtest_runs WHERE symbol=? ORDER BY created_at DESC LIMIT ?",
                    (symbol.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM backtest_runs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Metrics ───────────────────────────────────────────────────────────────

    def save_metrics(self, metrics: BacktestMetrics) -> None:
        with self._conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO backtest_metrics VALUES (
                    :run_id, :total_trades, :winning_trades, :losing_trades,
                    :win_rate, :profit_factor, :expectancy_per_trade,
                    :avg_win_pct, :avg_loss_pct, :largest_win, :largest_loss,
                    :consecutive_losses_max, :cagr, :max_drawdown_pct,
                    :max_drawdown_duration_days, :sharpe_ratio, :sortino_ratio,
                    :calmar_ratio, :recovery_factor,
                    :is_sharpe, :oos_sharpe, :walk_forward_efficiency,
                    :is_metrics_json, :oos_metrics_json
                )
            """, {
                "run_id": metrics.run_id,
                "total_trades": metrics.total_trades,
                "winning_trades": metrics.winning_trades,
                "losing_trades": metrics.losing_trades,
                "win_rate": metrics.win_rate,
                "profit_factor": metrics.profit_factor,
                "expectancy_per_trade": metrics.expectancy_per_trade,
                "avg_win_pct": metrics.avg_win_pct,
                "avg_loss_pct": metrics.avg_loss_pct,
                "largest_win": metrics.largest_win,
                "largest_loss": metrics.largest_loss,
                "consecutive_losses_max": metrics.consecutive_losses_max,
                "cagr": metrics.cagr,
                "max_drawdown_pct": metrics.max_drawdown_pct,
                "max_drawdown_duration_days": metrics.max_drawdown_duration_days,
                "sharpe_ratio": metrics.sharpe_ratio,
                "sortino_ratio": metrics.sortino_ratio,
                "calmar_ratio": metrics.calmar_ratio,
                "recovery_factor": metrics.recovery_factor,
                "is_sharpe": metrics.is_sharpe,
                "oos_sharpe": metrics.oos_sharpe,
                "walk_forward_efficiency": metrics.walk_forward_efficiency,
                "is_metrics_json": json.dumps(metrics.is_metrics) if metrics.is_metrics else None,
                "oos_metrics_json": json.dumps(metrics.oos_metrics) if metrics.oos_metrics else None,
            })

    def get_metrics(self, run_id: str) -> Optional[BacktestMetrics]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM backtest_metrics WHERE run_id=?", (run_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_metrics"] = json.loads(d.pop("is_metrics_json")) if d.get("is_metrics_json") else None
        d["oos_metrics"] = json.loads(d.pop("oos_metrics_json")) if d.get("oos_metrics_json") else None
        return BacktestMetrics(**d)

    # ── Trades ────────────────────────────────────────────────────────────────

    def save_trades(self, trades: list[BacktestTrade]) -> None:
        rows = [
            (
                t.trade_id, t.run_id, t.symbol, t.entry_bar, t.exit_bar,
                str(t.entry_date), str(t.exit_date), t.entry_price, t.exit_price,
                t.shares, t.direction, t.pnl, t.pnl_pct, t.bars_held,
                t.exit_reason, t.commission, t.slippage,
            )
            for t in trades
        ]
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO backtest_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )

    def get_trades(self, run_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_trades WHERE run_id=? ORDER BY entry_bar",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]
