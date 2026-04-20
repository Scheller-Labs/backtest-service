"""
backtest/config.py
Pydantic-settings v2 configuration for the backtest-service.
All env vars are prefixed BT_.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage
    db_path: str = "data/backtest/results.db"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "mds"
    minio_secret_key: str = "mds_secret"
    minio_bucket: str = "backtest-results"
    minio_secure: bool = False

    # Defaults
    initial_capital: float = 100_000.0
    default_commission: float = 0.65      # dollars per contract
    default_slippage: float = 0.005       # fraction of price
    market_data_cmd: str = "market-data"  # CLI to call for OHLCV

    # Backtest behaviour
    min_trades_required: int = 10         # warn if fewer trades generated
    max_holding_bars: int = 20            # safety cap if spec omits it


def get_settings() -> Settings:
    return Settings()
