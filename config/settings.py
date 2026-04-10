"""Loads and validates the YAML configuration, exposing a typed Config object."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (override wins on conflict)."""
    result = base.copy()
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


class Config:
    """Thin wrapper providing attribute-style access to nested YAML dicts."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def __getattr__(self, item: str) -> Any:
        try:
            val = self._data[item]
        except KeyError:
            raise AttributeError(f"Config has no key '{item}'") from None
        if isinstance(val, dict):
            return Config(val)
        return val

    def get(self, key: str, default: Any = None) -> Any:
        val = self._data.get(key, default)
        if isinstance(val, dict):
            return Config(val)
        return val

    def as_dict(self) -> Dict[str, Any]:
        return self._data

    def __repr__(self) -> str:
        return f"Config({list(self._data.keys())})"


def load_config(path: Optional[Path] = None) -> Config:
    """Load YAML config, optionally merging an env-specific override file."""
    path = path or _CONFIG_PATH
    with open(path) as f:
        data: Dict[str, Any] = yaml.safe_load(f)

    # Allow environment-specific overrides: config.local.yaml
    local_path = path.parent / f"{path.stem}.local.yaml"
    if local_path.exists():
        with open(local_path) as f:
            local_data = yaml.safe_load(f) or {}
        data = _deep_merge(data, local_data)

    # ── MT5 credentials (Windows / legacy) ───────────────────────────────────
    mt5_section = data.setdefault("mt5", {})
    if os.getenv("MT5_LOGIN"):
        mt5_section["login"] = int(os.environ["MT5_LOGIN"])
    if os.getenv("MT5_PASSWORD"):
        mt5_section["password"] = os.environ["MT5_PASSWORD"]
    if os.getenv("MT5_SERVER"):
        mt5_section["server"] = os.environ["MT5_SERVER"]
    if os.getenv("MT5_PATH"):
        mt5_section["path"] = os.environ["MT5_PATH"]

    # ── OANDA credentials (Mac-native) ────────────────────────────────────────
    oanda_section = data.setdefault("oanda", {})
    if os.getenv("OANDA_API_KEY"):
        oanda_section["api_key"] = os.environ["OANDA_API_KEY"]
    if os.getenv("OANDA_ACCOUNT_ID"):
        oanda_section["account_id"] = os.environ["OANDA_ACCOUNT_ID"]
    if os.getenv("OANDA_ENVIRONMENT"):
        oanda_section["environment"] = os.environ["OANDA_ENVIRONMENT"]

    # ── Twelve Data (optional premium data source) ────────────────────────────
    dp = data.setdefault("data_provider", {})
    if os.getenv("TWELVE_DATA_KEY"):
        dp["twelve_data_key"] = os.environ["TWELVE_DATA_KEY"]

    return Config(data)
