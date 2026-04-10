"""
SignalGenerator
===============
Translates raw model probabilities + technical context into actionable
BUY / SELL / HOLD signals with a confidence score.

Signal pipeline
---------------
1. Load latest bars and compute features
2. Run ensemble model inference  → (prob_buy, prob_sell)
3. Apply confirmation filters    → trend, session, volatility, news time
4. Require minimum confluence    → N out of M sub-signals agree
5. Emit TradeSignal with metadata
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..config.settings import Config

log = logging.getLogger(__name__)


@dataclass
class TradeSignal:
    symbol:     str
    direction:  int         # 1=buy, -1=sell, 0=hold
    confidence: float       # 0–1 probability from ensemble
    entry_price: float
    atr:        float
    spread:     float
    features:   Dict[str, float] = field(default_factory=dict)
    timestamp:  datetime         = field(default_factory=lambda: datetime.now(timezone.utc))
    reason:     str              = ""


class SignalGenerator:
    """
    Generates trade signals from model predictions + technical filters.

    Parameters
    ----------
    cfg           : Config
    ensemble_model: fitted EnsembleModel (or None for rule-based only)
    preprocessor  : fitted DataPreprocessor
    feature_eng   : FeatureEngineer
    """

    def __init__(
        self,
        cfg:            Config,
        ensemble_model: Any,
        preprocessor:   Any,
        feature_eng:    Any,
    ) -> None:
        self.cfg        = cfg
        self.ensemble   = ensemble_model
        self.preproc    = preprocessor
        self.feat_eng   = feature_eng

        sig_cfg = cfg.signals
        self.min_confidence: float = float(sig_cfg.get("min_confidence", 0.62))
        self.confluence_min: int   = int(sig_cfg.get("confluence_min", 2))
        self.session_filter: bool  = bool(sig_cfg.filters.get("session_filter", True))
        self.trend_filter:   bool  = bool(sig_cfg.filters.get("trend_filter", True))
        self.vol_filter:     bool  = bool(sig_cfg.filters.get("volatility_filter", True))
        self.spread_filter:  bool  = bool(sig_cfg.filters.get("spread_filter", True))
        self.max_spread:     float = float(sig_cfg.filters.get("max_spread_pips", 5.0))

    # ──────────────────────────────────────────────────────────────────────────

    def generate(
        self,
        symbol: str,
        df:     pd.DataFrame,
        spread: float = 2.0,
    ) -> TradeSignal:
        """
        Generate a signal for *symbol* using the latest data in *df*.

        Parameters
        ----------
        df     : raw OHLCV DataFrame (already fetched)
        spread : current spread in pips
        """
        # Feature engineering
        feat_df = self.feat_eng.build(df)

        # Extract current bar's key values
        last  = feat_df.iloc[-1]
        entry = float(last["close"])
        atr   = float(last.get("atr", entry * 0.001))

        # ── Filters ──
        reasons = []
        if self.spread_filter and spread > self.max_spread:
            return TradeSignal(symbol, 0, 0.0, entry, atr, spread,
                               reason=f"Spread {spread:.1f} > {self.max_spread}")

        if self.session_filter and not self._in_active_session():
            return TradeSignal(symbol, 0, 0.0, entry, atr, spread,
                               reason="Outside active trading session")

        if self.vol_filter and self._is_low_volatility(last):
            return TradeSignal(symbol, 0, 0.0, entry, atr, spread,
                               reason="Volatility too low")

        # ── Model inference ──
        try:
            X_live    = self.preproc.transform_live(feat_df)
            # EnsembleModel.predict_proba expects dict of base model preds
            # For live use we use the ensemble's direct proba from a single input
            proba     = self._model_predict(X_live)   # (1, 2)
            prob_buy  = float(proba[0, 1])
            prob_sell = float(proba[0, 0])
        except Exception as exc:
            log.error("Model inference failed for %s: %s", symbol, exc)
            return TradeSignal(symbol, 0, 0.0, entry, atr, spread, reason=f"Inference error: {exc}")

        # ── Confluence signals ──
        confluence_buy  = self._count_confluence_buy(last)
        confluence_sell = self._count_confluence_sell(last)

        # ── Decision logic ──
        direction   = 0
        confidence  = 0.0
        reason_parts= []

        if (prob_buy > self.min_confidence
                and (not self.trend_filter or self._trend_aligned(last, 1))
                and confluence_buy >= self.confluence_min):
            direction  = 1
            confidence = prob_buy
            reason_parts.append(f"p_buy={prob_buy:.3f}, confluence={confluence_buy}")

        elif (prob_sell > self.min_confidence
                and (not self.trend_filter or self._trend_aligned(last, -1))
                and confluence_sell >= self.confluence_min):
            direction  = -1
            confidence = prob_sell
            reason_parts.append(f"p_sell={prob_sell:.3f}, confluence={confluence_sell}")

        reason = "; ".join(reason_parts) if reason_parts else "No signal"

        # Key features snapshot for logging / explainability
        features_snap = {
            "rsi_14":     float(last.get("rsi_14", 50)),
            "adx":        float(last.get("adx", 0)),
            "atr_pct":    float(last.get("atr_pct", 0)),
            "macd_hist":  float(last.get("macd_hist", 0)),
            "bb_pct":     float(last.get("bb_pct", 0.5)),
            "trend_align":float(last.get("trend_alignment", 0.5)),
            "prob_buy":   prob_buy,
            "prob_sell":  prob_sell,
        }

        log.info(
            "Signal %s | dir=%+d conf=%.3f | %s",
            symbol, direction, confidence, reason,
        )

        return TradeSignal(
            symbol=symbol, direction=direction, confidence=confidence,
            entry_price=entry, atr=atr, spread=spread,
            features=features_snap, reason=reason,
        )

    # ──────────────────────────────────────────────────────────────────────────

    def _model_predict(self, X_live: np.ndarray) -> np.ndarray:
        """
        Handle both single-model (LSTM/Transformer) and ensemble inference.
        EnsembleModel needs dict of base preds; for single use we route directly.
        """
        if hasattr(self.ensemble, "predict_proba"):
            if hasattr(self.ensemble, "meta_model"):
                # It's the EnsembleModel — we need base model preds
                # If we only have one model, fall through to direct
                try:
                    lstm_prob = self.ensemble.lstm.predict_proba(X_live) if hasattr(self.ensemble, "lstm") else None
                    tf_prob   = self.ensemble.transformer.predict_proba(X_live) if hasattr(self.ensemble, "transformer") else None
                    gbm_prob  = None
                    if hasattr(self.ensemble, "gbm"):
                        X_flat = X_live[:, -1, :]  # use last timestep for GBM
                        gbm_prob = self.ensemble.gbm.predict_proba(X_flat)

                    base = {}
                    if lstm_prob is not None: base["lstm"] = lstm_prob
                    if tf_prob   is not None: base["transformer"] = tf_prob
                    if gbm_prob  is not None: base["gbm"] = gbm_prob

                    if base:
                        return self.ensemble.predict_proba(base)
                except Exception:
                    pass
            return self.ensemble.predict_proba(X_live)
        raise RuntimeError("Ensemble model has no predict_proba.")

    def _trend_aligned(self, row: pd.Series, direction: int) -> bool:
        """Higher-TF trend must agree with signal direction."""
        trend = float(row.get("trend_alignment", 0.5))
        if direction == 1:
            return trend >= 0.5
        return trend <= 0.5

    def _is_low_volatility(self, row: pd.Series) -> bool:
        atr_pct = float(row.get("atr_pct", 0.01))
        return atr_pct < 0.0002   # below 0.02% ATR → skip

    def _count_confluence_buy(self, row: pd.Series) -> int:
        score = 0
        if float(row.get("rsi_14", 50)) < 70 and float(row.get("rsi_14", 50)) > 40:
            score += 1
        if float(row.get("macd_hist", 0)) > 0:
            score += 1
        if float(row.get("adx", 0)) > 20:
            score += 1
        if float(row.get("bb_pct", 0.5)) > 0.5:
            score += 1
        if float(row.get("di_spread", 0)) > 0:
            score += 1
        if float(row.get("candle_bull", 0)) == 1:
            score += 1
        return score

    def _count_confluence_sell(self, row: pd.Series) -> int:
        score = 0
        if float(row.get("rsi_14", 50)) > 30 and float(row.get("rsi_14", 50)) < 60:
            score += 1
        if float(row.get("macd_hist", 0)) < 0:
            score += 1
        if float(row.get("adx", 0)) > 20:
            score += 1
        if float(row.get("bb_pct", 0.5)) < 0.5:
            score += 1
        if float(row.get("di_spread", 0)) < 0:
            score += 1
        if float(row.get("candle_bull", 0)) == 0:
            score += 1
        return score

    @staticmethod
    def _in_active_session() -> bool:
        """Return True if now is within London or New York session (UTC)."""
        h = datetime.now(timezone.utc).hour
        # London: 07:00–16:00, NY: 13:00–21:00 UTC (overlap 13–16 best)
        return 7 <= h < 21
