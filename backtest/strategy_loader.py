"""
backtest/strategy_loader.py
Loads and validates a strategy specification from a JSON or YAML file.
"""

import json
from pathlib import Path

from backtest.models import StrategySpec


def load_strategy(path: str | Path) -> StrategySpec:
    """
    Load a StrategySpec from a JSON or YAML file.

    Args:
        path: Path to the strategy spec file (.json or .yaml/.yml).

    Returns:
        Validated StrategySpec instance.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file format is unsupported or the spec is invalid.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Strategy spec file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        raw = json.loads(p.read_text())
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("pyyaml is required to load YAML strategy specs") from exc
        raw = yaml.safe_load(p.read_text())
    else:
        raise ValueError(f"Unsupported strategy spec format: {suffix}. Use .json or .yaml")

    return StrategySpec.model_validate(raw)
