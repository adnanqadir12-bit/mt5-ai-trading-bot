"""
DataPreprocessor
================
Transforms raw OHLCV DataFrames into clean, normalised numpy arrays ready
for ML models.

Pipeline
--------
1. Clean NaN / inf values
2. Remove outlier bars (price spikes)
3. Build the label column (forward return direction)
4. Scale features (RobustScaler per feature column)
5. Create sliding-window sequences for LSTM / Transformer
6. Perform train / val / test split (time-ordered, no leakage)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from ..config.settings import Config

log = logging.getLogger(__name__)


class DataPreprocessor:
    """Stateful preprocessor: fits scalers on training data only."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.seq_len: int = int(cfg.data.get("sequence_length", 60))
        self.horizon: int = int(cfg.models.prediction.get("horizon", 3))
        self.threshold: float = float(cfg.models.prediction.get("threshold", 0.0003))
        self.train_ratio: float = float(cfg.data.get("train_ratio", 0.70))
        self.val_ratio: float = float(cfg.data.get("val_ratio", 0.15))

        self._scalers: Dict[str, RobustScaler] = {}
        self._feature_cols: List[str] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def prepare(
        self, df: pd.DataFrame
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],  # train (X, y)
        Tuple[np.ndarray, np.ndarray],  # val   (X, y)
        Tuple[np.ndarray, np.ndarray],  # test  (X, y)
        List[str],                       # feature names
    ]:
        """Full pipeline: clean → label → scale → sequence → split."""
        df = self._clean(df)
        df = self._add_labels(df)
        df = df.dropna()

        if len(df) < self.seq_len + self.horizon + 10:
            raise ValueError(f"Not enough data: {len(df)} rows after cleaning.")

        # Identify feature columns (everything except label columns)
        label_cols = ["label", "forward_return"]
        self._feature_cols = [c for c in df.columns if c not in label_cols]

        # Time-ordered split indices
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end   = train_end + int(n * self.val_ratio)

        train_df = df.iloc[:train_end]
        val_df   = df.iloc[train_end:val_end]
        test_df  = df.iloc[val_end:]

        log.info("Split sizes — train: %d, val: %d, test: %d", len(train_df), len(val_df), len(test_df))

        # Fit scalers on train only
        self._fit_scalers(train_df)

        X_train, y_train = self._to_sequences(train_df)
        X_val,   y_val   = self._to_sequences(val_df)
        X_test,  y_test  = self._to_sequences(test_df)

        log.info(
            "Sequence shapes — X_train: %s, X_val: %s, X_test: %s",
            X_train.shape, X_val.shape, X_test.shape,
        )
        return (X_train, y_train), (X_val, y_val), (X_test, y_test), self._feature_cols

    def transform_live(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform the latest *seq_len* rows for live inference.
        Scalers must have been fitted (via prepare) before calling this.
        """
        if not self._scalers:
            raise RuntimeError("Scalers not fitted. Call prepare() on training data first.")
        df = self._clean(df).dropna()
        df = df[self._feature_cols].copy()
        scaled = self._scale_df(df)
        arr = scaled.values[-self.seq_len:]  # last window
        if len(arr) < self.seq_len:
            # Pad with zeros at front if not enough bars
            pad = np.zeros((self.seq_len - len(arr), arr.shape[1]))
            arr = np.vstack([pad, arr])
        return arr[np.newaxis, ...]  # (1, seq_len, features)

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Replace inf
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        # Remove rows where OHLC makes no sense
        if "open" in df.columns:
            bad = (df["high"] < df["low"]) | (df["close"] <= 0) | (df["open"] <= 0)
            if bad.any():
                log.debug("Dropping %d malformed OHLC rows", bad.sum())
                df = df[~bad]
        # Remove extreme price spikes (> 5σ from rolling median)
        if "close" in df.columns:
            roll_med = df["close"].rolling(50, min_periods=10).median()
            roll_std = df["close"].rolling(50, min_periods=10).std()
            spike = (df["close"] - roll_med).abs() > 5 * roll_std
            if spike.any():
                log.debug("Removing %d spike bars", spike.sum())
                df = df[~spike]
        return df

    def _add_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create the target label:
          1  = price rises by > threshold over next *horizon* bars
         -1  = price falls by > threshold
          0  = sideways (filtered out for training by default)
        """
        df = df.copy()
        future_close = df["close"].shift(-self.horizon)
        df["forward_return"] = (future_close - df["close"]) / df["close"]

        conditions = [
            df["forward_return"] >  self.threshold,
            df["forward_return"] < -self.threshold,
        ]
        df["label"] = np.select(conditions, [1, 0], default=-1)

        # Optionally drop sideways (label == -1) during training
        # We keep -1 so the model can learn to abstain
        return df

    def _fit_scalers(self, df: pd.DataFrame) -> None:
        """Fit one RobustScaler per feature column on training data."""
        self._scalers = {}
        for col in self._feature_cols:
            scaler = RobustScaler()
            scaler.fit(df[[col]].values)
            self._scalers[col] = scaler

    def _scale_df(self, df: pd.DataFrame) -> pd.DataFrame:
        scaled = df.copy()
        for col in self._feature_cols:
            if col in self._scalers:
                scaled[col] = self._scalers[col].transform(df[[col]].values)
        return scaled

    def _to_sequences(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Slide a window of *seq_len* over the feature DataFrame."""
        feat_df = self._scale_df(df[self._feature_cols])
        labels  = df["label"].values

        X_list, y_list = [], []
        data = feat_df.values

        for i in range(self.seq_len, len(data)):
            if labels[i] == -1:
                continue  # skip sideways for sequence creation
            X_list.append(data[i - self.seq_len : i])
            y_list.append(int(labels[i]))

        if not X_list:
            return np.empty((0, self.seq_len, len(self._feature_cols))), np.empty(0, dtype=int)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int64)
        return X, y

    # ──────────────────────────────────────────────────────────────────────────
    # Flat (non-sequential) feature matrix for GBM
    # ──────────────────────────────────────────────────────────────────────────

    def prepare_flat(
        self, df: pd.DataFrame
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        List[str],
    ]:
        """Same pipeline but returns 2-D arrays (n_samples, n_features) for GBMs."""
        df = self._clean(df)
        df = self._add_labels(df)
        df = df.dropna()
        df = df[df["label"] != -1]  # remove sideways

        label_cols = ["label", "forward_return"]
        self._feature_cols = [c for c in df.columns if c not in label_cols]

        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end   = train_end + int(n * self.val_ratio)

        train_df = df.iloc[:train_end]
        val_df   = df.iloc[train_end:val_end]
        test_df  = df.iloc[val_end:]

        self._fit_scalers(train_df)

        def _split(split_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
            scaled = self._scale_df(split_df[self._feature_cols])
            return scaled.values.astype(np.float32), split_df["label"].values.astype(int)

        return _split(train_df), _split(val_df), _split(test_df), self._feature_cols
