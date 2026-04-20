"""
backtest/cli.py
Typer CLI for the backtest-service.

Machine-readable JSON → stdout. Human-readable progress → stderr (Rich).
"""

import json
import sys
import tempfile
from datetime import date
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from backtest.config import get_settings
from backtest.models import OptionsSpreadSpec, StrategySpec
from backtest.strategy_loader import load_strategy

app = typer.Typer(
    name="backtest",
    help="Backtesting service — run strategy simulations against historical OHLCV data.",
    add_completion=False,
)

stdout = Console(file=sys.stdout, highlight=False)
stderr = Console(file=sys.stderr)

_settings = None
_store = None
_engine = None


def _get_deps():
    global _settings, _store, _engine
    if _engine is None:
        from backtest.engine import BacktestEngine
        from backtest.storage.results_store import ResultsStore
        _settings = get_settings()
        _store = ResultsStore(_settings.db_path)
        _engine = BacktestEngine(_settings, _store)
    return _settings, _store, _engine


def _out(data: dict | list) -> None:
    print(json.dumps(data, default=str, indent=2))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def run(
    strategy: str = typer.Option(..., "--strategy", help="Path to strategy spec JSON/YAML"),
    symbol: str = typer.Option(..., "--symbol", "-s", help="Ticker symbol, e.g. AAPL"),
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD"),
    commission: Optional[float] = typer.Option(None, "--commission", help="Commission per contract ($)"),
    slippage: Optional[float] = typer.Option(None, "--slippage", help="Slippage fraction (default 0.005)"),
    capital: Optional[float] = typer.Option(None, "--capital", help="Initial capital ($)"),
) -> None:
    """
    Run a backtest for a strategy + symbol over a date range.

    Examples:
      backtest run --strategy spec.json --symbol AAPL --start 2019-01-01 --end 2024-12-31
      backtest run --strategy spec.json --symbol SPY --start 2020-01-01 --end 2024-12-31 --capital 50000
    """
    try:
        spec = load_strategy(strategy)
    except Exception as e:
        stderr.print(f"[red]Error loading strategy spec:[/red] {e}")
        raise typer.Exit(code=1)

    settings, store, engine = _get_deps()
    stderr.print(f"Running backtest: [bold]{spec.name}[/bold] on [bold]{symbol.upper()}[/bold] "
                 f"{start} → {end}")

    try:
        report = engine.run(
            spec=spec,
            symbol=symbol,
            start_date=date.fromisoformat(start),
            end_date=date.fromisoformat(end),
            commission=commission,
            slippage_pct=slippage,
            initial_capital=capital,
        )
        _out(report.model_dump())

        # Human-readable summary to stderr
        m = report.metrics
        status = "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]"
        stderr.print(f"\n{status} — {m.total_trades} trades | "
                     f"Win rate: {m.win_rate:.1%} | "
                     f"Sharpe: {m.sharpe_ratio:.2f} | "
                     f"Max DD: {m.max_drawdown_pct:.1%}")
        if report.failures:
            for f in report.failures:
                stderr.print(f"  [red]✗[/red] {f}")

    except Exception as e:
        stderr.print(f"[red]Backtest error:[/red] {e}")
        raise typer.Exit(code=1)


@app.command(name="walk-forward")
def walk_forward(
    strategy: str = typer.Option(..., "--strategy", help="Path to strategy spec JSON/YAML"),
    symbol: str = typer.Option(..., "--symbol", "-s", help="Ticker symbol"),
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD"),
    windows: int = typer.Option(3, "--windows", help="Number of walk-forward windows"),
    is_ratio: float = typer.Option(0.70, "--is-ratio", help="In-sample fraction (default 0.70)"),
) -> None:
    """
    Run walk-forward validation (IS/OOS split across N windows).

    Examples:
      backtest walk-forward --strategy spec.json --symbol AAPL --start 2019-01-01 --end 2024-12-31
      backtest walk-forward --strategy spec.json --symbol SPY --windows 5 --start 2016-01-01 --end 2024-12-31
    """
    try:
        spec = load_strategy(strategy)
    except Exception as e:
        stderr.print(f"[red]Error loading strategy spec:[/red] {e}")
        raise typer.Exit(code=1)

    settings, store, engine = _get_deps()
    stderr.print(f"Walk-forward: [bold]{spec.name}[/bold] on [bold]{symbol.upper()}[/bold] "
                 f"— {windows} windows, IS ratio={is_ratio:.0%}")

    from backtest.walk_forward import run_walk_forward
    try:
        wf_report = run_walk_forward(
            engine=engine,
            spec=spec,
            symbol=symbol,
            start_date=date.fromisoformat(start),
            end_date=date.fromisoformat(end),
            n_windows=windows,
            is_ratio=is_ratio,
        )
        _out(wf_report.model_dump())

        status = "[green]PASS[/green]" if wf_report.passed else "[red]FAIL[/red]"
        stderr.print(f"\n{status} — Avg efficiency: {wf_report.avg_efficiency:.2f} "
                     f"| Avg OOS Sharpe: {wf_report.avg_oos_sharpe:.2f}")

    except Exception as e:
        stderr.print(f"[red]Walk-forward error:[/red] {e}")
        raise typer.Exit(code=1)


@app.command()
def report(
    run_id: str = typer.Option(..., "--run-id", help="Backtest run UUID"),
) -> None:
    """
    Retrieve the full backtest report for a completed run.

    Example:
      backtest report --run-id <uuid>
    """
    settings, store, engine = _get_deps()
    run_obj = store.get_run(run_id)
    if not run_obj:
        stderr.print(f"[red]Run not found:[/red] {run_id}")
        raise typer.Exit(code=1)

    metrics = store.get_metrics(run_id)
    trades = store.get_trades(run_id)

    _out({
        "run": run_obj.model_dump(),
        "metrics": metrics.model_dump() if metrics else None,
        "trades": trades,
    })


@app.command(name="list")
def list_runs(
    symbol: Optional[str] = typer.Option(None, "--symbol", "-s"),
    limit: int = typer.Option(20, "--limit", help="Max results to return"),
) -> None:
    """
    List recent backtest runs.

    Example:
      backtest list --symbol AAPL --limit 10
    """
    settings, store, engine = _get_deps()
    runs = store.list_runs(symbol=symbol, limit=limit)
    _out({"count": len(runs), "runs": runs})


@app.command(name="options-sim")
def options_sim(
    strategy: str = typer.Option(..., "--strategy", help="Path to OptionsSpreadSpec JSON"),
    symbol: str = typer.Option(..., "--symbol", "-s", help="Ticker symbol, e.g. SPY"),
    start: str = typer.Option(..., "--start", help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="End date YYYY-MM-DD"),
    capital: Optional[float] = typer.Option(None, "--capital", help="Initial capital ($)"),
    commission: Optional[float] = typer.Option(None, "--commission", help="Commission per contract ($)"),
    slippage: Optional[float] = typer.Option(None, "--slippage", help="Slippage fraction"),
) -> None:
    """
    Simulate an options spread strategy using Black-Scholes with stored IV data.

    P&L is computed from option premium changes, not underlying price changes.
    Requires IV rank history — run `market-data iv-rank-backfill` first.

    Spread spec JSON fields: spread_type, target_dte, short_delta, long_delta,
    profit_target_pct, stop_loss_pct, entry_conditions, filter_conditions.

    Examples:
      backtest options-sim --strategy vrp_put_spread.json --symbol SPY --start 2023-01-01 --end 2024-12-31
    """
    import json as _json

    try:
        spec = OptionsSpreadSpec.model_validate(_json.loads(open(strategy).read()))
    except Exception as e:
        stderr.print(f"[red]Error loading options spread spec:[/red] {e}")
        raise typer.Exit(code=1)

    settings, store, engine = _get_deps()
    eff_capital  = capital    or settings.initial_capital
    eff_comm     = commission or settings.default_commission
    eff_slippage = slippage   or settings.default_slippage

    stderr.print(
        f"Options-sim: [bold]{spec.name}[/bold] "
        f"({spec.spread_type}, {spec.target_dte}DTE, "
        f"δ{spec.short_delta:.0%}/{spec.long_delta:.0%}) "
        f"on [bold]{symbol.upper()}[/bold] {start} → {end}"
    )

    try:
        # Fetch OHLCV + indicators + IV rank (same as regular run)
        from datetime import date as _date
        from backtest.indicators import compute_indicators
        from backtest.metrics import check_thresholds, compute_metrics
        from backtest.options_simulator import run_options_signals
        import uuid as _uuid

        start_date = _date.fromisoformat(start)
        end_date   = _date.fromisoformat(end)

        # Reuse engine internals
        df = engine._fetch_ohlcv(symbol, start_date, end_date)
        if df.empty:
            raise ValueError(f"No OHLCV data for {symbol} {start}→{end}")

        iv_df = engine._fetch_iv_rank_series(symbol, start_date, end_date)
        if iv_df.empty:
            stderr.print(
                f"[yellow]Warning:[/yellow] No IV rank data found for {symbol}. "
                f"Run: market-data iv-rank-backfill --symbol {symbol} --start {start} --yes"
            )
            raise typer.Exit(code=1)

        df = engine._join_iv_rank(df, iv_df)
        df = compute_indicators(df)

        n_iv = int(df["current_iv"].notna().sum())
        stderr.print(f"  Data: {len(df)} bars, {n_iv} bars with IV data")

        run_id = str(_uuid.uuid4())
        trades = run_options_signals(
            df=df,
            spec=spec,
            run_id=run_id,
            initial_capital=eff_capital,
            commission=eff_comm,
            slippage_pct=eff_slippage,
        )
        stderr.print(f"  Generated {len(trades)} trades")

        from backtest.models import BacktestRun
        import datetime as _dt
        run_obj = BacktestRun(
            run_id=run_id,
            strategy_name=spec.name,
            strategy_version=spec.version,
            symbol=symbol.upper(),
            start_date=start_date,
            end_date=end_date,
            initial_capital=eff_capital,
            commission_per_contract=eff_comm,
            slippage_pct=eff_slippage,
            status="complete",
            completed_at=_dt.datetime.utcnow(),
        )

        metrics = compute_metrics(run_id, trades, eff_capital)
        failures = check_thresholds(metrics)
        passed = len(failures) == 0

        from backtest.models import BacktestReport
        report = BacktestReport(
            run=run_obj,
            metrics=metrics,
            trade_count=len(trades),
            passed=passed,
            failures=failures,
        )

        # Persist
        store.save_run(run_obj)
        if trades:
            store.save_trades(trades)
        store.save_metrics(metrics)

        _out(report.model_dump())

        m = metrics
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        stderr.print(
            f"\n{status} — {m.total_trades} trades | "
            f"Win rate: {m.win_rate:.1%} | "
            f"Profit factor: {m.profit_factor:.2f} | "
            f"Sharpe: {m.sharpe_ratio:.2f} | "
            f"Max DD: {m.max_drawdown_pct:.1%}"
        )
        if failures:
            for f in failures:
                stderr.print(f"  [red]✗[/red] {f}")

    except typer.Exit:
        raise
    except Exception as e:
        stderr.print(f"[red]Options-sim error:[/red] {e}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app()


if __name__ == "__main__":
    main()
