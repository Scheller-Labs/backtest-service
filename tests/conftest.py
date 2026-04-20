# tests/conftest.py
# Shared fixtures for backtest-service tests.
import os
import pytest

# Point to a temp SQLite DB so tests don't touch real data
os.environ.setdefault("BT_DB_PATH", "/tmp/backtest_test.db")
os.environ.setdefault("BT_MINIO_ENDPOINT", "localhost:9000")
os.environ.setdefault("BT_MARKET_DATA_CMD", "market-data")
