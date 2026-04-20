"""
tests/unit/test_cli.py
CLI contract tests for backtest-service — verifies JSON output schema.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from backtest.cli import app

runner = CliRunner()


@pytest.fixture
def strategy_spec_file(tmp_path):
    spec = {
        "name": "test_strategy",
        "version": "1.0",
        "asset_class": "equities",
        "timeframe": "swing",
        "entry_conditions": ["rsi_14 is not None and rsi_14 < 50"],
        "exit_conditions": ["rsi_14 is not None and rsi_14 > 65"],
        "stop_conditions": ["position_pnl_pct is not None and position_pnl_pct < -0.05"],
        "filter_conditions": [],
        "max_holding_bars": 10,
        "per_trade_risk_pct": 0.01,
    }
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(spec))
    return str(f)


class TestRunCommand:

    def test_run_outputs_valid_json(self, strategy_spec_file):
        mock_report = {
            "run": {
                "run_id": "abc-123", "strategy_name": "test_strategy",
                "strategy_version": "1.0", "symbol": "AAPL",
                "start_date": "2020-01-01", "end_date": "2021-12-31",
                "initial_capital": 100000.0, "commission_per_contract": 0.65,
                "slippage_pct": 0.005, "created_at": "2026-03-23T10:00:00",
                "completed_at": "2026-03-23T10:01:00", "status": "complete",
                "error_message": None,
            },
            "metrics": {
                "run_id": "abc-123", "total_trades": 20, "winning_trades": 12,
                "losing_trades": 8, "win_rate": 0.60, "profit_factor": 2.0,
                "expectancy_per_trade": 45.0, "avg_win_pct": 0.02,
                "avg_loss_pct": -0.01, "largest_win": 500.0, "largest_loss": -200.0,
                "consecutive_losses_max": 3, "cagr": 0.18, "max_drawdown_pct": -0.12,
                "max_drawdown_duration_days": 25, "sharpe_ratio": 1.4,
                "sortino_ratio": 1.9, "calmar_ratio": 1.5, "recovery_factor": 2.8,
                "is_sharpe": None, "oos_sharpe": None,
                "walk_forward_efficiency": None, "is_metrics": None, "oos_metrics": None,
            },
            "equity_curve_url": None,
            "trade_count": 20,
            "passed": True,
            "failures": [],
        }

        with patch("backtest.cli._get_deps") as mock_deps:
            mock_engine = MagicMock()
            mock_engine.run.return_value = MagicMock(**{
                "model_dump.return_value": mock_report,
                "passed": True,
                "failures": [],
                "metrics": MagicMock(
                    total_trades=20, win_rate=0.60,
                    sharpe_ratio=1.4, max_drawdown_pct=-0.12,
                ),
            })
            mock_deps.return_value = (MagicMock(), MagicMock(), mock_engine)

            result = runner.invoke(app, [
                "run", "--strategy", strategy_spec_file,
                "--symbol", "AAPL",
                "--start", "2020-01-01",
                "--end", "2021-12-31",
            ])

        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert "run" in parsed
        assert "metrics" in parsed
        assert parsed["run"]["strategy_name"] == "test_strategy"

    def test_run_fails_on_bad_spec(self, tmp_path):
        bad_spec = tmp_path / "bad.json"
        bad_spec.write_text('{"invalid": true}')  # missing required fields

        result = runner.invoke(app, [
            "run", "--strategy", str(bad_spec),
            "--symbol", "AAPL",
            "--start", "2020-01-01",
            "--end", "2021-12-31",
        ])
        assert result.exit_code == 1

    def test_run_missing_strategy_flag(self):
        result = runner.invoke(app, [
            "run", "--symbol", "AAPL",
            "--start", "2020-01-01", "--end", "2021-12-31",
        ])
        assert result.exit_code != 0


class TestReportCommand:

    def test_report_outputs_valid_json(self):
        mock_run = MagicMock()
        mock_run.model_dump.return_value = {"run_id": "abc-123", "status": "complete"}
        mock_metrics = MagicMock()
        mock_metrics.model_dump.return_value = {"run_id": "abc-123", "sharpe_ratio": 1.4}

        with patch("backtest.cli._get_deps") as mock_deps:
            mock_store = MagicMock()
            mock_store.get_run.return_value = mock_run
            mock_store.get_metrics.return_value = mock_metrics
            mock_store.get_trades.return_value = []
            mock_deps.return_value = (MagicMock(), mock_store, MagicMock())

            result = runner.invoke(app, ["report", "--run-id", "abc-123"])

        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert "run" in parsed
        assert "metrics" in parsed
        assert "trades" in parsed

    def test_report_not_found(self):
        with patch("backtest.cli._get_deps") as mock_deps:
            mock_store = MagicMock()
            mock_store.get_run.return_value = None
            mock_deps.return_value = (MagicMock(), mock_store, MagicMock())

            result = runner.invoke(app, ["report", "--run-id", "nonexistent"])

        assert result.exit_code == 1


class TestListCommand:

    def test_list_outputs_valid_json(self):
        with patch("backtest.cli._get_deps") as mock_deps:
            mock_store = MagicMock()
            mock_store.list_runs.return_value = [
                {"run_id": "abc-123", "strategy_name": "test", "symbol": "AAPL"}
            ]
            mock_deps.return_value = (MagicMock(), mock_store, MagicMock())

            result = runner.invoke(app, ["list"])

        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert "count" in parsed
        assert "runs" in parsed
        assert parsed["count"] == 1


class TestHelpCommands:

    def test_root_help(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "backtest" in result.output.lower()

    def test_run_help(self):
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0

    def test_walk_forward_help(self):
        result = runner.invoke(app, ["walk-forward", "--help"])
        assert result.exit_code == 0

    def test_report_help(self):
        result = runner.invoke(app, ["report", "--help"])
        assert result.exit_code == 0

    def test_list_help(self):
        result = runner.invoke(app, ["list", "--help"])
        assert result.exit_code == 0
