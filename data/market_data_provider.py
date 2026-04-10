"""
MarketDataProvider
==================
Fetches historical and live OHLCV data on macOS (no MT5 required).

Sources (in priority order)
---------------------------
1. yfinance  — free, no API key, covers gold + all forex pairs
2. Twelve Data — optional premium source (higher rate limits, more reliable live data)

Symbol mapping
--------------
Bot symbol  →  yfinance ticker  →  OANDA instrument
XAUUSD      →  GC=F             →  XAU_USD
EURUSD      →  EURUSD=X         →  EUR_USD
GBPUSD      →  GBPUSD=X         →  GBP_USD
... etc.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    log.warning("yfinance not installed. Run: pip install yfinance")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Symbol & timeframe mappings
# ─────────────────────────────────────────────────────────────────────────────

YFINANCE_SYMBOLS: Dict[str, str] = {
    "XAUUSD": "GC=F",        # Gold Futures — closest to spot gold
    "XAGUSD": "SI=F",        # Silver Futures
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "USDCHF": "CHF=X",
    "NZDUSD": "NZDUSD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURGBP": "EURGBP=X",
    "USDSGD": "SGD=X",
}

# yfinance interval strings
YF_INTERVAL_MAP: Dict[str, str] = {
    "M1":  "1m",
    "M5":  "5m",
    "M15": "15m",
    "M30": "30m",
    "H1":  "1h",
    "H4":  "4h",   # Note: yfinance doesn't have native 4h; we resample from 1h
    "D1":  "1d",
    "W1":  "1wk",
}

# yfinance max period per interval (API limitation)
YF_MAX_PERIOD: Dict[str, str] = {
    "1m":  "7d",
    "5m":  "60d",
    "15m": "60d",
    "30m": "60d",
    "1h":  "730d",
    "1d":  "max",
    "1wk": "max",
}


class MarketDataProvider:
    """
    Mac-native market data provider using yfinance (free) with optional
    Twelve Data fallback for premium real-time quotes.

    Usage
    -----
    provider = MarketDataProvider(cfg)
    df = provider.get_rates("XAUUSD", "H1", n_bars=2000)
    price = provider.get_current_price("XAUUSD")
    """

    def __init__(self, cfg=None, twelve_data_key: str = "") -> None:
        self.cfg = cfg
        self._twelve_key = twelve_data_key
        cache_dir = Path("data/cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir = cache_dir

    # ──────────────────────────────────────────────────────────────────────────
    # Main fetch interface (mirrors MT5DataCollector API)
    # ──────────────────────────────────────────────────────────────────────────

    def get_rates(
        self,
        symbol:    str,
        timeframe: str,
        n_bars:    int = 2000,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Return OHLCV DataFrame.
        Columns: open, high, low, close, tick_volume
        Index  : datetime (UTC, timezone-aware)
        """
        cache_file = self._cache_dir / f"{symbol}_{timeframe}_{n_bars}.parquet"

        # Use cache if fresh (< 15 minutes old)
        if use_cache and cache_file.exists():
            age = (time.time() - cache_file.stat().st_mtime) / 60
            if age < 15:
                log.debug("Cache hit for %s %s (%.0f min old)", symbol, timeframe, age)
                return pd.read_parquet(cache_file)

        df = self._fetch_yfinance(symbol, timeframe, n_bars)

        if df is None or df.empty:
            if self._twelve_key:
                df = self._fetch_twelve_data(symbol, timeframe, n_bars)
            if df is None or df.empty:
                log.error("All data sources failed for %s %s", symbol, timeframe)
                return pd.DataFrame()

        # Trim to requested bar count
        if len(df) > n_bars:
            df = df.iloc[-n_bars:]

        df.to_parquet(cache_file)
        log.info("Fetched %d bars for %s %s via yfinance", len(df), symbol, timeframe)
        return df

    def get_multi_tf_data(
        self,
        symbol:     str,
        timeframes: List[str],
        n_bars:     int = 2000,
    ) -> Dict[str, pd.DataFrame]:
        result: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            try:
                result[tf] = self.get_rates(symbol, tf, n_bars)
            except Exception as exc:
                log.warning("Failed %s %s: %s", symbol, tf, exc)
        return result

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        """
        Return (bid, ask) approximation.
        yfinance doesn't have real-time bid/ask — we use last close ± half-spread.
        For live trading use OANDA's live prices via OANDAConnector.
        """
        try:
            ticker = YFINANCE_SYMBOLS.get(symbol, symbol)
            data   = yf.Ticker(ticker).fast_info
            price  = float(data.last_price)
            spread = 0.0002 if "JPY" not in symbol else 0.02
            return price - spread / 2, price + spread / 2
        except Exception as exc:
            log.warning("get_current_price failed for %s: %s", symbol, exc)
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # yfinance backend
    # ──────────────────────────────────────────────────────────────────────────

    def _fetch_yfinance(
        self, symbol: str, timeframe: str, n_bars: int
    ) -> Optional[pd.DataFrame]:
        if not YFINANCE_AVAILABLE:
            return None

        ticker_sym = YFINANCE_SYMBOLS.get(symbol)
        if ticker_sym is None:
            log.warning("No yfinance mapping for %s", symbol)
            return None

        # H4 not natively supported → download 1h and resample
        resample_to_h4 = (timeframe == "H4")
        yf_tf = YF_INTERVAL_MAP.get("H1" if resample_to_h4 else timeframe)
        if yf_tf is None:
            log.warning("Unsupported timeframe: %s", timeframe)
            return None

        # Calculate how many days of data we need
        bars_needed = n_bars * (4 if resample_to_h4 else 1)
        days = self._bars_to_days(yf_tf, bars_needed)
        period = f"{min(days, 729)}d"

        # Cap at yfinance limits
        max_period = YF_MAX_PERIOD.get(yf_tf, "60d")
        if max_period != "max":
            max_days = int(max_period.replace("d", ""))
            days = min(days, max_days)
            period = f"{days}d"

        try:
            raw = yf.download(
                ticker_sym,
                period=period,
                interval=yf_tf,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            log.error("yfinance download failed for %s: %s", symbol, exc)
            return None

        if raw is None or raw.empty:
            return None

        df = self._normalise_yf_df(raw)

        # Resample 1h → 4h if needed
        if resample_to_h4:
            df = self._resample_ohlcv(df, "4h")

        return df

    @staticmethod
    def _normalise_yf_df(raw: pd.DataFrame) -> pd.DataFrame:
        """Flatten MultiIndex columns and rename to standard names."""
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        col_map = {
            "Open":   "open",
            "High":   "high",
            "Low":    "low",
            "Close":  "close",
            "Volume": "tick_volume",
        }
        df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})

        # Ensure UTC timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")

        df.index.name = "time"

        # Ensure required columns exist
        for col in ["open", "high", "low", "close"]:
            if col not in df.columns:
                return pd.DataFrame()
        if "tick_volume" not in df.columns:
            df["tick_volume"] = 0.0

        df = df[["open", "high", "low", "close", "tick_volume"]].copy()
        df = df.dropna(subset=["open", "high", "low", "close"])
        df = df[df["close"] > 0]
        df.sort_index(inplace=True)
        return df

    @staticmethod
    def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
        """Resample OHLCV to a lower frequency."""
        resampled = df.resample(rule).agg({
            "open":        "first",
            "high":        "max",
            "low":         "min",
            "close":       "last",
            "tick_volume": "sum",
        }).dropna()
        return resampled

    @staticmethod
    def _bars_to_days(interval: str, n_bars: int) -> int:
        bars_per_day = {
            "1m": 1440, "5m": 288, "15m": 96, "30m": 48,
            "1h": 24, "4h": 6, "1d": 1,
        }
        bpd = bars_per_day.get(interval, 24)
        # Add 30% buffer for weekends / market closures
        return int(n_bars / bpd * 1.4) + 5

    # ──────────────────────────────────────────────────────────────────────────
    # Twelve Data backend (optional premium)
    # ──────────────────────────────────────────────────────────────────────────

    def _fetch_twelve_data(
        self, symbol: str, timeframe: str, n_bars: int
    ) -> Optional[pd.DataFrame]:
        if not REQUESTS_AVAILABLE or not self._twelve_key:
            return None

        tf_map = {
            "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
            "H1": "1h", "H4": "4h", "D1": "1day",
        }
        interval = tf_map.get(timeframe)
        if not interval:
            return None

        url = "https://api.twelvedata.com/time_series"
        params = {
            "symbol":    symbol,
            "interval":  interval,
            "outputsize":min(n_bars, 5000),
            "order":     "ASC",
            "apikey":    self._twelve_key,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            data = resp.json()
            if data.get("status") == "error":
                log.warning("Twelve Data error: %s", data.get("message"))
                return None

            values = data.get("values", [])
            if not values:
                return None

            df = pd.DataFrame(values)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            df.set_index("datetime", inplace=True)
            df.index.name = "time"
            df = df.rename(columns={
                "open": "open", "high": "high",
                "low": "low", "close": "close", "volume": "tick_volume",
            })
            for col in ["open", "high", "low", "close"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if "tick_volume" in df.columns:
                df["tick_volume"] = pd.to_numeric(df["tick_volume"], errors="coerce").fillna(0)
            else:
                df["tick_volume"] = 0.0
            df = df[["open", "high", "low", "close", "tick_volume"]].dropna()
            df.sort_index(inplace=True)
            log.info("Twelve Data fetched %d bars for %s %s", len(df), symbol, timeframe)
            return df
        except Exception as exc:
            log.error("Twelve Data fetch failed: %s", exc)
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # Synthetic fallback (for testing with no internet)
    # ──────────────────────────────────────────────────────────────────────────

    def generate_synthetic(self, symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
        log.warning("Generating synthetic data for %s %s", symbol, timeframe)
        rng = np.random.default_rng(42)
        start_prices = {
            "XAUUSD": 2000.0, "EURUSD": 1.08, "GBPUSD": 1.26,
            "USDJPY": 150.0,  "AUDUSD": 0.65, "USDCAD": 1.35,
        }
        S0    = start_prices.get(symbol, 1.0)
        sigma = 0.0015
        rets  = rng.normal(0, sigma, n_bars)
        prices= S0 * np.exp(np.cumsum(rets))
        noise = rng.uniform(0.0005, 0.002, n_bars)
        opens = np.roll(prices, 1); opens[0] = S0
        highs = np.maximum(opens, prices) * (1 + noise)
        lows  = np.minimum(opens, prices) * (1 - noise)

        freq_map = {
            "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
            "H1": "1h", "H4": "4h", "D1": "1D",
        }
        freq = freq_map.get(timeframe, "1h")
        idx  = pd.date_range(end=pd.Timestamp.utcnow(), periods=n_bars, freq=freq, tz="UTC")
        df   = pd.DataFrame({
            "open": opens, "high": highs, "low": lows,
            "close": prices, "tick_volume": rng.integers(100, 5000, n_bars).astype(float),
        }, index=idx)
        df.index.name = "time"
        return df
