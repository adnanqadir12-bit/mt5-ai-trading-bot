"""
MT5DataCollector
================
Handles all data acquisition from the MetaTrader 5 terminal:
  - Historical OHLCV bars (multiple timeframes)
  - Live tick streaming
  - Account / symbol metadata
  - Optional caching to Parquet for fast offline reloads
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    mt5 = None  # type: ignore

from ..config.settings import Config

log = logging.getLogger(__name__)

# MT5 timeframe constants mapped to readable strings
TF_MAP: Dict[str, int] = {
    "M1":  mt5.TIMEFRAME_M1  if MT5_AVAILABLE else 1,
    "M5":  mt5.TIMEFRAME_M5  if MT5_AVAILABLE else 5,
    "M15": mt5.TIMEFRAME_M15 if MT5_AVAILABLE else 15,
    "M30": mt5.TIMEFRAME_M30 if MT5_AVAILABLE else 30,
    "H1":  mt5.TIMEFRAME_H1  if MT5_AVAILABLE else 60,
    "H4":  mt5.TIMEFRAME_H4  if MT5_AVAILABLE else 240,
    "D1":  mt5.TIMEFRAME_D1  if MT5_AVAILABLE else 1440,
    "W1":  mt5.TIMEFRAME_W1  if MT5_AVAILABLE else 10080,
    "MN1": mt5.TIMEFRAME_MN1 if MT5_AVAILABLE else 43200,
}


class MT5DataCollector:
    """
    Connects to a running MetaTrader 5 terminal and fetches market data.

    Usage
    -----
    collector = MT5DataCollector(cfg)
    collector.connect()
    df = collector.get_rates("XAUUSD", "H1", n_bars=2000)
    collector.disconnect()
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._connected = False
        cache_dir = Path(cfg.data.get("cache_dir", "data/cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir = cache_dir

    # ──────────────────────────────────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            log.warning("MetaTrader5 package not installed — running in DEMO/BACKTEST mode.")
            self._connected = False
            return False

        init_kwargs: Dict = {}
        if self.cfg.mt5.get("path"):
            init_kwargs["path"] = self.cfg.mt5.path
        if self.cfg.mt5.get("login"):
            init_kwargs["login"] = int(self.cfg.mt5.login)
        if self.cfg.mt5.get("password"):
            init_kwargs["password"] = self.cfg.mt5.password
        if self.cfg.mt5.get("server"):
            init_kwargs["server"] = self.cfg.mt5.server
        init_kwargs["timeout"] = int(self.cfg.mt5.get("timeout", 60000))

        if not mt5.initialize(**init_kwargs):
            err = mt5.last_error()
            log.error("MT5 initialize failed: %s", err)
            return False

        acct = mt5.account_info()
        log.info(
            "Connected to MT5 | Account: %s | Broker: %s | Balance: %.2f %s",
            acct.login, acct.company, acct.balance, acct.currency,
        )
        self._connected = True
        return True

    def disconnect(self) -> None:
        if MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False
            log.info("MT5 connection closed.")

    # ──────────────────────────────────────────────────────────────────────────
    # Rate Fetching
    # ──────────────────────────────────────────────────────────────────────────

    def get_rates(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int = 5000,
        from_date: Optional[datetime] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Return OHLCV DataFrame for *symbol* on *timeframe*.

        Columns: open, high, low, close, tick_volume, spread, real_volume
        Index  : datetime (UTC, timezone-aware)
        """
        cache_file = self._cache_dir / f"{symbol}_{timeframe}_{n_bars}.parquet"

        if use_cache and cache_file.exists():
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
            if age_hours < 1:  # Fresh enough
                log.debug("Loading %s %s from cache.", symbol, timeframe)
                return pd.read_parquet(cache_file)

        if self._connected and MT5_AVAILABLE:
            df = self._fetch_from_mt5(symbol, timeframe, n_bars, from_date)
        else:
            log.warning("Not connected — trying cache or generating synthetic data.")
            if cache_file.exists():
                return pd.read_parquet(cache_file)
            df = self._generate_synthetic_data(symbol, timeframe, n_bars)

        if df is not None and len(df):
            df.to_parquet(cache_file)
        return df

    def _fetch_from_mt5(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int,
        from_date: Optional[datetime],
    ) -> pd.DataFrame:
        tf_const = TF_MAP.get(timeframe)
        if tf_const is None:
            raise ValueError(f"Unknown timeframe: {timeframe}")

        if from_date:
            rates = mt5.copy_rates_from(symbol, tf_const, from_date, n_bars)
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, n_bars)

        if rates is None or len(rates) == 0:
            log.error("No data returned for %s %s | error: %s", symbol, timeframe, mt5.last_error())
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        df.sort_index(inplace=True)
        log.info("Fetched %d bars for %s %s", len(df), symbol, timeframe)
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Multi-Symbol / Multi-Timeframe Batch Fetch
    # ──────────────────────────────────────────────────────────────────────────

    def get_multi_tf_data(
        self,
        symbol: str,
        timeframes: List[str],
        n_bars: int = 5000,
    ) -> Dict[str, pd.DataFrame]:
        """Return dict of {timeframe: DataFrame} for all requested timeframes."""
        result: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            try:
                result[tf] = self.get_rates(symbol, tf, n_bars)
            except Exception as exc:
                log.error("Failed to fetch %s %s: %s", symbol, tf, exc)
        return result

    def get_all_symbols_data(
        self,
        timeframe: str = "H1",
        n_bars: int = 3000,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch primary + forex symbols for correlation / cross-asset features."""
        symbols = (
            self.cfg.symbols.get("primary", []) +
            self.cfg.symbols.get("forex", [])
        )
        if isinstance(symbols, Config):
            symbols = list(symbols.as_dict().values())

        result: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                result[sym] = self.get_rates(sym, timeframe, n_bars)
            except Exception as exc:
                log.warning("Skipping %s: %s", sym, exc)
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Live Tick / Price
    # ──────────────────────────────────────────────────────────────────────────

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        """Return (bid, ask) or None if not connected."""
        if not (self._connected and MT5_AVAILABLE):
            return None
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return tick.bid, tick.ask

    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        if not (self._connected and MT5_AVAILABLE):
            return None
        info = mt5.symbol_info(symbol)
        if info is None:
            return None
        return {
            "digits": info.digits,
            "point": info.point,
            "trade_tick_size": info.trade_tick_size,
            "trade_contract_size": info.trade_contract_size,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "spread": info.spread,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Synthetic Data (for testing without MT5)
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_synthetic_data(
        self, symbol: str, timeframe: str, n_bars: int
    ) -> pd.DataFrame:
        """
        Generate synthetic OHLCV using geometric Brownian motion.
        Used when MT5 is not available (CI, testing, demo).
        """
        log.warning("Generating synthetic data for %s %s (%d bars)", symbol, timeframe, n_bars)
        rng = np.random.default_rng(seed=42)

        # Calibrate starting price
        start_prices = {
            "XAUUSD": 2000.0, "EURUSD": 1.08, "GBPUSD": 1.26,
            "USDJPY": 150.0, "AUDUSD": 0.65, "USDCAD": 1.35,
        }
        S0 = start_prices.get(symbol, 1.0)
        mu = 0.0001
        sigma = 0.0015
        dt = 1

        log_returns = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), n_bars)
        prices = S0 * np.exp(np.cumsum(log_returns))

        # Build OHLC from close
        noise = rng.uniform(0.0001, 0.001, n_bars)
        opens  = np.roll(prices, 1); opens[0] = S0
        highs  = np.maximum(opens, prices) * (1 + noise)
        lows   = np.minimum(opens, prices) * (1 - noise)
        closes = prices
        volumes = rng.integers(100, 10000, n_bars).astype(float)

        freq_map = {
            "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
            "H1": "1h", "H4": "4h", "D1": "1D",
        }
        freq = freq_map.get(timeframe, "1h")
        idx = pd.date_range(end=pd.Timestamp.utcnow(), periods=n_bars, freq=freq, tz="UTC")

        df = pd.DataFrame({
            "open": opens, "high": highs, "low": lows,
            "close": closes, "tick_volume": volumes,
            "spread": rng.integers(1, 5, n_bars).astype(float),
            "real_volume": volumes,
        }, index=idx)
        df.index.name = "time"
        return df
