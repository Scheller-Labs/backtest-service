"""
tests/unit/test_engine.py
Unit tests for BacktestEngine — uses mocked market-data CLI output
so no real API calls are made.
"""

import json
import tempfile
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backtest.config import Settings
from backtest.engine import BacktestEngine
from backtest.models import StrategySpec
from backtest.storage.results_store import ResultsStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_settings(tmp_path):
    s = Settings(
        db_path=str(tmp_path / "test.db"),
        market_data_cmd="market-data",
    )
    return s


@pytest.fixture
def store(tmp_settings):
    return ResultsStore(tmp_settings.db_path)


@pytest.fixture
def engine(tmp_settings, store):
    return BacktestEngine(tmp_settings, store)


@pytest.fixture
def simple_spec():
    return StrategySpec(
        name="test_strategy",
        version="1.0",
        entry_conditions=["rsi_14 is not None and rsi_14 < 50"],
        exit_conditions=["rsi_14 is not None and rsi_14 > 65"],
        stop_conditions=["position_pnl_pct is not None and position_pnl_pct < -0.05"],
        filter_conditions=[],
        max_holding_bars=10,
        per_trade_risk_pct=0.01,
    )


def _make_mock_ohlcv_json(n: int = 300) -> str:
    """Generate a fake market-data CLI JSON response."""
    import numpy as np
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    closes = 100 + np.arange(n, dtype=float) * 0.3
    schema = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    data = [
        [str(d.date()), "TEST",
         float(c - 0.1), float(c + 0.5), float(c - 0.5), float(c), 1_000_000.0]
        for d, c in zip(dates, closes)
    ]
    return json.dumps({
        "symbol": "TEST", "data_type": "ohlcv",
        "source": "cache", "coverage": "complete", "gaps": [],
        "rows": n, "schema": schema, "data": data,
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBacktestEngine:

    def test_run_returns_report(self, engine, simple_spec):
        mock_json = _make_mock_ohlcv_json(300)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=mock_json, stderr=""
            )
            report = engine.run(
                spec=simple_spec,
                symbol="TEST",
                start_date=date(2020, 1, 1),
                end_date=date(2021, 12, 31),
            )
        assert report.run.strategy_name == "test_strategy"
        assert report.run.symbol == "TEST"
        assert report.run.status == "complete"
        assert isinstance(report.metrics.total_trades, int)
        assert isinstance(report.passed, bool)

    def test_run_persists_to_store(self, engine, store, simple_spec):
        mock_json = _make_mock_ohlcv_json(300)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=mock_json, stderr=""
            )
            report = engine.run(
                spec=simple_spec, symbol="TEST",
                start_date=date(2020, 1, 1), end_date=date(2021, 12, 31),
            )

        persisted_run = store.get_run(report.run.run_id)
        assert persisted_run is not None
        assert persisted_run.status == "complete"

        persisted_metrics = store.get_metrics(report.run.run_id)
        assert persisted_metrics is not None
        assert persisted_metrics.total_trades == report.metrics.total_trades

    def test_run_marks_failed_on_empty_data(self, engine, simple_spec):
        empty_json = json.dumps({
            "symbol": "EMPTY", "data_type": "ohlcv",
            "source": "cache", "coverage": "missing", "gaps": [],
            "rows": 0, "schema": [], "data": [],
        })
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=empty_json, stderr=""
            )
            with pytest.raises(ValueError, match="No OHLCV data"):
                engine.run(
                    spec=simple_spec, symbol="EMPTY",
                    start_date=date(2020, 1, 1), end_date=date(2020, 3, 31),
                )

    def test_run_marks_failed_on_cli_error(self, engine, simple_spec):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="Connection refused"
            )
            with pytest.raises(RuntimeError, match="market-data CLI failed"):
                engine.run(
                    spec=simple_spec, symbol="TEST",
                    start_date=date(2020, 1, 1), end_date=date(2020, 3, 31),
                )

    def test_run_report_has_pass_fail_verdict(self, engine, simple_spec):
        mock_json = _make_mock_ohlcv_json(300)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=mock_json, stderr=""
            )
            report = engine.run(
                spec=simple_spec, symbol="TEST",
                start_date=date(2020, 1, 1), end_date=date(2021, 12, 31),
            )
        assert isinstance(report.passed, bool)
        assert isinstance(report.failures, list)

    def test_run_custom_capital(self, engine, simple_spec):
        mock_json = _make_mock_ohlcv_json(300)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=mock_json, stderr=""
            )
            report = engine.run(
                spec=simple_spec, symbol="TEST",
                start_date=date(2020, 1, 1), end_date=date(2021, 12, 31),
                initial_capital=50_000.0,
            )
        assert report.run.initial_capital == 50_000.0
