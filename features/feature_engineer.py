"""
FeatureEngineer
===============
Transforms raw OHLCV DataFrames into rich feature sets for ML models.

Feature groups
--------------
1.  Price-derived          — log-returns, normalised OHLC ratios
2.  Trend indicators       — EMA, SMA, MACD, ADX, Ichimoku
3.  Momentum               — RSI, Stochastic, CCI, Williams %R, MFI, ROC
4.  Volatility             — ATR (normalised), Bollinger Width, Keltner, Donchian
5.  Volume                 — OBV, VWAP-deviation, volume z-score
6.  Price-action patterns  — Candle shape, body/wick ratios, inside bar, etc.
7.  Market regime          — Trend strength, Hurst exponent, fractal dimension
8.  Multi-timeframe        — Higher-TF EMAs passed in as context columns
9.  Cross-asset correlation — Pairwise rolling correlation with DXY / other pairs
10. Statistical moments    — Rolling skew, kurtosis, autocorrelation
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config.settings import Config

log = logging.getLogger(__name__)


def _safe_div(a: pd.Series, b: pd.Series, fill: float = 0.0) -> pd.Series:
    return a.div(b.replace(0, np.nan)).fillna(fill)


class FeatureEngineer:
    """
    Call FeatureEngineer(cfg).build(df) to get a feature-enriched DataFrame.

    Parameters
    ----------
    cfg : Config
        Master configuration object.
    extra_dfs : dict, optional
        Additional DataFrames keyed by label (e.g. {"H4": df_h4, "DXY": df_dxy}).
        Their close prices / indicators are resampled/ffill-merged onto the main df.
    """

    def __init__(self, cfg: Config, extra_dfs: Optional[Dict[str, pd.DataFrame]] = None) -> None:
        self.cfg = cfg
        self.extra_dfs = extra_dfs or {}
        self._ind_cfg = cfg.features.indicators
        self._pa_cfg  = cfg.features.price_action
        self._vol_cfg = cfg.features.volatility
        self._reg_cfg = cfg.features.regime

    # ──────────────────────────────────────────────────────────────────────────
    # Entry point
    # ──────────────────────────────────────────────────────────────────────────

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with all feature columns appended."""
        df = df.copy()

        df = self._price_features(df)
        df = self._trend_features(df)
        df = self._momentum_features(df)
        df = self._volatility_features(df)
        df = self._volume_features(df)
        df = self._price_action_features(df)
        df = self._regime_features(df)
        df = self._statistical_features(df)

        if self.extra_dfs:
            df = self._merge_extra(df)

        # Drop raw OHLCV after feature creation (keep normalised versions)
        # Uncomment to drop: df.drop(columns=["open","high","low","close","tick_volume","real_volume","spread"], errors="ignore", inplace=True)

        log.info("Feature matrix shape: %s  |  columns: %d", df.shape, len(df.columns))
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 1. Price features
    # ──────────────────────────────────────────────────────────────────────────

    def _price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c, o, h, l = df["close"], df["open"], df["high"], df["low"]

        df["log_return"]   = np.log(c / c.shift(1))
        df["log_return_2"] = np.log(c / c.shift(2))
        df["log_return_5"] = np.log(c / c.shift(5))

        # Candle metrics
        body = (c - o).abs()
        rng  = (h - l).replace(0, np.nan)
        df["body_pct"]       = _safe_div(body, rng)
        df["upper_wick_pct"] = _safe_div(h - pd.concat([c, o], axis=1).max(axis=1), rng)
        df["lower_wick_pct"] = _safe_div(pd.concat([c, o], axis=1).min(axis=1) - l, rng)
        df["close_pos"]      = _safe_div(c - l, rng)   # 0=bottom  1=top of range
        df["gap_pct"]        = _safe_div((o - c.shift(1)), c.shift(1))

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 2. Trend indicators
    # ──────────────────────────────────────────────────────────────────────────

    def _trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        cfg = self._ind_cfg

        # EMAs
        for p in cfg.as_dict().get("ema_periods", [8, 21, 50, 100, 200]):
            df[f"ema_{p}"] = c.ewm(span=p, adjust=False).mean()
            df[f"ema_{p}_dist"] = _safe_div(c - df[f"ema_{p}"], df[f"ema_{p}"])

        # SMAs
        for p in cfg.as_dict().get("sma_periods", [20, 50, 200]):
            df[f"sma_{p}"] = c.rolling(p).mean()

        # EMA slope (angle proxy)
        df["ema_21_slope"] = df["ema_21"].diff(3)

        # MACD
        fast = int(cfg.as_dict().get("macd_fast", 12))
        slow = int(cfg.as_dict().get("macd_slow", 26))
        sig  = int(cfg.as_dict().get("macd_signal", 9))
        ema_fast = c.ewm(span=fast, adjust=False).mean()
        ema_slow = c.ewm(span=slow, adjust=False).mean()
        df["macd"]        = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=sig, adjust=False).mean()
        df["macd_hist"]   = df["macd"] - df["macd_signal"]
        df["macd_cross"]  = np.sign(df["macd_hist"]) - np.sign(df["macd_hist"].shift(1))

        # ADX / DI
        df = self._adx(df, int(cfg.as_dict().get("adx_period", 14)))

        # Ichimoku
        df = self._ichimoku(df)

        # Donchian channel (trend channel)
        for p in [20, 55]:
            df[f"donchian_upper_{p}"] = df["high"].rolling(p).max()
            df[f"donchian_lower_{p}"] = df["low"].rolling(p).min()
            df[f"donchian_mid_{p}"]   = (df[f"donchian_upper_{p}"] + df[f"donchian_lower_{p}"]) / 2
            df[f"donchian_pos_{p}"]   = _safe_div(
                c - df[f"donchian_lower_{p}"],
                df[f"donchian_upper_{p}"] - df[f"donchian_lower_{p}"]
            )

        return df

    def _adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        h, l, c = df["high"], df["low"], df["close"]
        prev_c = c.shift(1)

        tr = pd.concat([
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ], axis=1).max(axis=1)

        plus_dm  = (h - h.shift(1)).clip(lower=0)
        minus_dm = (l.shift(1) - l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm > minus_dm, 0.0)
        minus_dm = minus_dm.where(minus_dm > plus_dm, 0.0)

        atr_s   = tr.ewm(alpha=1/period, adjust=False).mean()
        plus_di  = 100 * plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr_s
        minus_di = 100 * minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr_s
        dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df["adx"]       = dx.ewm(alpha=1/period, adjust=False).mean().fillna(0)
        df["plus_di"]   = plus_di
        df["minus_di"]  = minus_di
        df["di_spread"] = plus_di - minus_di
        return df

    def _ichimoku(self, df: pd.DataFrame, t: int=9, k: int=26, s: int=52) -> pd.DataFrame:
        h, l, c = df["high"], df["low"], df["close"]
        tenkan  = (h.rolling(t).max() + l.rolling(t).min()) / 2
        kijun   = (h.rolling(k).max() + l.rolling(k).min()) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(k)
        senkou_b = ((h.rolling(s).max() + l.rolling(s).min()) / 2).shift(k)
        chikou   = c.shift(-k)

        df["ichi_tenkan"]   = tenkan
        df["ichi_kijun"]    = kijun
        df["ichi_tk_cross"] = np.sign(tenkan - kijun) - np.sign((tenkan - kijun).shift(1))
        df["ichi_above_cloud"] = (c > senkou_a) & (c > senkou_b)
        df["ichi_cloud_thick"] = (senkou_a - senkou_b).abs()
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 3. Momentum indicators
    # ──────────────────────────────────────────────────────────────────────────

    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c, h, l = df["close"], df["high"], df["low"]
        v = df.get("tick_volume", df.get("real_volume", pd.Series(1, index=df.index)))
        cfg = self._ind_cfg

        # RSI (multiple periods)
        for p in cfg.as_dict().get("rsi_periods", [7, 14, 21]):
            df[f"rsi_{p}"] = self._rsi(c, p)
            df[f"rsi_{p}_zscore"] = self._zscore(df[f"rsi_{p}"], 50)

        # Stochastic
        sk = int(cfg.as_dict().get("stoch_k", 14))
        sd = int(cfg.as_dict().get("stoch_d", 3))
        lowest_l  = l.rolling(sk).min()
        highest_h = h.rolling(sk).max()
        stoch_k   = 100 * _safe_div(c - lowest_l, highest_h - lowest_l)
        df["stoch_k"] = stoch_k
        df["stoch_d"] = stoch_k.rolling(sd).mean()
        df["stoch_cross"] = np.sign(df["stoch_k"] - df["stoch_d"]) - np.sign((df["stoch_k"] - df["stoch_d"]).shift(1))

        # CCI
        cci_p = int(cfg.as_dict().get("cci_period", 20))
        tp = (h + l + c) / 3
        mean_dev = tp.rolling(cci_p).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        df["cci"] = _safe_div(tp - tp.rolling(cci_p).mean(), 0.015 * mean_dev)

        # Williams %R
        wr_p = int(cfg.as_dict().get("williams_r_period", 14))
        df["williams_r"] = -100 * _safe_div(
            h.rolling(wr_p).max() - c,
            h.rolling(wr_p).max() - l.rolling(wr_p).min()
        )

        # MFI
        mfi_p = int(cfg.as_dict().get("mfi_period", 14))
        df["mfi"] = self._mfi(h, l, c, v, mfi_p)

        # Rate-of-change
        for p in [5, 10, 20]:
            df[f"roc_{p}"] = c.pct_change(p) * 100

        # Momentum
        df["momentum_10"] = c - c.shift(10)

        return df

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        up   = delta.clip(lower=0)
        down = (-delta).clip(lower=0)
        rs   = up.ewm(com=period - 1, adjust=False).mean() / \
               down.ewm(com=period - 1, adjust=False).mean().replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    @staticmethod
    def _mfi(h, l, c, v, period: int) -> pd.Series:
        tp  = (h + l + c) / 3
        rmf = tp * v
        pos = rmf.where(tp > tp.shift(1), 0.0)
        neg = rmf.where(tp < tp.shift(1), 0.0)
        mfr = pos.rolling(period).sum() / neg.rolling(period).sum().replace(0, np.nan)
        return 100 - 100 / (1 + mfr)

    @staticmethod
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        mu  = series.rolling(window).mean()
        std = series.rolling(window).std().replace(0, np.nan)
        return (series - mu) / std

    # ──────────────────────────────────────────────────────────────────────────
    # 4. Volatility
    # ──────────────────────────────────────────────────────────────────────────

    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]
        cfg = self._ind_cfg

        # ATR
        atr_p = int(cfg.as_dict().get("atr_period", 14))
        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df["atr"]      = tr.ewm(alpha=1/atr_p, adjust=False).mean()
        df["atr_pct"]  = _safe_div(df["atr"], c)
        df["atr_norm"] = self._zscore(df["atr_pct"], 50)

        # Bollinger Bands
        bb_p  = int(cfg.as_dict().get("bb_period", 20))
        bb_k  = float(cfg.as_dict().get("bb_std", 2.0))
        bb_mid   = c.rolling(bb_p).mean()
        bb_std   = c.rolling(bb_p).std()
        df["bb_upper"]   = bb_mid + bb_k * bb_std
        df["bb_lower"]   = bb_mid - bb_k * bb_std
        df["bb_width"]   = _safe_div(df["bb_upper"] - df["bb_lower"], bb_mid)
        df["bb_pct"]     = _safe_div(c - df["bb_lower"], df["bb_upper"] - df["bb_lower"])
        df["bb_squeeze"] = df["bb_width"] < df["bb_width"].rolling(50).quantile(0.2)

        # Keltner Channel
        kc_mid   = c.ewm(span=20, adjust=False).mean()
        df["kc_upper"] = kc_mid + 1.5 * df["atr"]
        df["kc_lower"] = kc_mid - 1.5 * df["atr"]

        # BB inside KC → squeeze signal
        df["squeeze_signal"] = (
            (df["bb_upper"] < df["kc_upper"]) &
            (df["bb_lower"] > df["kc_lower"])
        ).astype(int)

        # Historical volatility
        lr = np.log(c / c.shift(1))
        for p in [10, 20, 30]:
            df[f"hist_vol_{p}"] = lr.rolling(p).std() * np.sqrt(252)

        # True range normalised
        df["true_range_pct"] = _safe_div(tr, c)

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 5. Volume
    # ──────────────────────────────────────────────────────────────────────────

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        v = df.get("tick_volume", df.get("real_volume", pd.Series(1.0, index=df.index)))
        v = v.replace(0, np.nan).fillna(1)

        df["volume"]        = v
        df["volume_zscore"] = self._zscore(v, 20)
        df["volume_ratio"]  = v / v.rolling(20).mean().replace(0, np.nan)

        # OBV
        direction = np.sign(c.diff())
        df["obv"] = (v * direction).cumsum()
        df["obv_zscore"] = self._zscore(df["obv"], 50)

        # Volume-weighted price deviation (VWAP proxy)
        tp = (df["high"] + df["low"] + c) / 3
        df["vwap"] = (tp * v).rolling(20).sum() / v.rolling(20).sum()
        df["vwap_dev"] = _safe_div(c - df["vwap"], df["vwap"])

        # CMF (Chaikin Money Flow)
        mfv = ((c - df["low"]) - (df["high"] - c)) / (df["high"] - df["low"]).replace(0, np.nan) * v
        df["cmf"] = mfv.rolling(20).sum() / v.rolling(20).sum()

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 6. Price-action patterns
    # ──────────────────────────────────────────────────────────────────────────

    def _price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c, o, h, l = df["close"], df["open"], df["high"], df["low"]

        # Candle direction
        df["candle_bull"] = (c > o).astype(int)

        # Doji
        body = (c - o).abs()
        rng  = h - l
        df["is_doji"] = (body < 0.1 * rng).astype(int)

        # Hammer / Shooting star
        lower_wick = pd.concat([c, o], axis=1).min(axis=1) - l
        upper_wick = h - pd.concat([c, o], axis=1).max(axis=1)
        df["is_hammer"]        = ((lower_wick > 2 * body) & (upper_wick < body) & (c > o)).astype(int)
        df["is_shooting_star"]  = ((upper_wick > 2 * body) & (lower_wick < body) & (c < o)).astype(int)

        # Engulfing
        prev_o, prev_c = o.shift(1), c.shift(1)
        df["bull_engulf"] = ((c > prev_o) & (o < prev_c) & (c > o) & (prev_c < prev_o)).astype(int)
        df["bear_engulf"] = ((c < prev_o) & (o > prev_c) & (c < o) & (prev_c > prev_o)).astype(int)

        # Inside / outside bar
        df["inside_bar"]  = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(int)
        df["outside_bar"] = ((h >= h.shift(1)) & (l <= l.shift(1))).astype(int)

        # Consecutive candles count
        df["consec_bull"] = df["candle_bull"].groupby(
            (df["candle_bull"] != df["candle_bull"].shift()).cumsum()
        ).cumcount() + 1
        df["consec_bull"] = df["consec_bull"] * df["candle_bull"]

        # Support / resistance proximity (rolling max/min distance)
        for p in [20, 50]:
            swing_h = h.rolling(p).max()
            swing_l = l.rolling(p).min()
            df[f"dist_to_high_{p}"] = _safe_div(swing_h - c, c)
            df[f"dist_to_low_{p}"]  = _safe_div(c - swing_l, c)

        # Pivot points (daily)
        # Approximated using rolling 24-bar max/min (adjust for TF)
        for p in [5, 20]:
            pivot = (h.rolling(p).max() + l.rolling(p).min() + c) / 3
            df[f"pivot_{p}_dist"] = _safe_div(c - pivot, pivot)

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 7. Market regime
    # ──────────────────────────────────────────────────────────────────────────

    def _regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]

        # Trend regime: EMA alignment score
        emas = [f"ema_{p}" for p in [8, 21, 50] if f"ema_{p}" in df.columns]
        if len(emas) >= 2:
            aligned = pd.Series(0.0, index=df.index)
            for i in range(len(emas) - 1):
                aligned += (df[emas[i]] > df[emas[i+1]]).astype(float)
            df["trend_alignment"] = aligned / (len(emas) - 1)  # 0=bearish, 1=bullish

        # ADX-based regime
        if "adx" in df.columns:
            df["regime_trending"] = (df["adx"] > 25).astype(int)

        # Hurst exponent (approximate via R/S analysis on rolling window)
        df["hurst"] = self._rolling_hurst(c, window=100)

        # Fractal efficiency (Kaufman)
        for p in [10, 20]:
            net_move = (c - c.shift(p)).abs()
            path     = c.diff().abs().rolling(p).sum()
            df[f"efficiency_ratio_{p}"] = _safe_div(net_move, path)

        # Z-score of price relative to rolling mean
        df["price_zscore_20"] = self._zscore(c, 20)
        df["price_zscore_50"] = self._zscore(c, 50)

        return df

    @staticmethod
    def _rolling_hurst(series: pd.Series, window: int = 100) -> pd.Series:
        """Approximate Hurst exponent using a simplified R/S analysis."""
        def hurst_rs(x):
            if len(x) < 20:
                return 0.5
            lags = range(2, min(20, len(x) // 2))
            tau  = []
            for lag in lags:
                sub = np.array([x[i::lag] for i in range(lag)])
                rs  = []
                for s in sub:
                    if len(s) < 2:
                        continue
                    r = max(s) - min(s)
                    sigma = np.std(s, ddof=1)
                    if sigma > 0:
                        rs.append(r / sigma)
                if rs:
                    tau.append(np.mean(rs))
            if not tau or len(tau) < 2:
                return 0.5
            try:
                coef = np.polyfit(np.log(list(lags[:len(tau)])), np.log(tau), 1)
                return float(np.clip(coef[0], 0.0, 1.0))
            except Exception:
                return 0.5

        return series.rolling(window, min_periods=window // 2).apply(hurst_rs, raw=True).fillna(0.5)

    # ──────────────────────────────────────────────────────────────────────────
    # 8. Statistical moments
    # ──────────────────────────────────────────────────────────────────────────

    def _statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        lr = np.log(df["close"] / df["close"].shift(1))

        for p in [10, 20]:
            df[f"skew_{p}"]  = lr.rolling(p).skew()
            df[f"kurt_{p}"]  = lr.rolling(p).kurt()
            df[f"autocorr_{p}"] = lr.rolling(p + 5).apply(
                lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 1 else 0, raw=True
            )

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # 9. Multi-timeframe & cross-asset merge
    # ──────────────────────────────────────────────────────────────────────────

    def _merge_extra(self, df: pd.DataFrame) -> pd.DataFrame:
        for label, ext_df in self.extra_dfs.items():
            if ext_df is None or ext_df.empty:
                continue
            try:
                # Reindex to main df's index using forward fill
                ext_close = ext_df["close"].reindex(df.index, method="ffill")
                df[f"ctx_{label}_close"] = ext_close
                df[f"ctx_{label}_return"] = np.log(ext_close / ext_close.shift(1))

                # Rolling correlation with main close
                corr_w = int(self.cfg.features.cross_asset.as_dict().get("correlation_window", 20))
                df[f"ctx_{label}_corr"] = df["close"].rolling(corr_w).corr(ext_close)

                # Relative trend: is main close above/below context EMA?
                ctx_ema = ext_close.ewm(span=21, adjust=False).mean()
                df[f"ctx_{label}_above_ema"] = (ext_close > ctx_ema).astype(int)

            except Exception as exc:
                log.warning("Could not merge extra df '%s': %s", label, exc)
        return df
