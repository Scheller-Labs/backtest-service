-- backtest/migrations/001_backtest_schema.sql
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
