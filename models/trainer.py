"""
ModelTrainer
============
Orchestrates the full train/val/test cycle across all three model types
(LSTM, Transformer, GBM) and the ensemble meta-learner.

Pipeline
--------
1. Receive pre-processed (X, y) splits for sequential and flat data
2. Train each base model with early stopping on val
3. Generate OOF predictions for stacking
4. Train ensemble meta-learner
5. Evaluate on held-out test set
6. Save all models and return a metrics report
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, f1_score, precision_score, recall_score,
)

from ..config.settings import Config
from .lstm_model import LSTMModel
from .transformer_model import TransformerModel
from .gbm_model import GBMModel
from .ensemble_model import EnsembleModel

log = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trains all models, assembles the ensemble, and saves everything.

    Parameters
    ----------
    cfg        : Config
    save_dir   : directory for persisted model artefacts
    """

    def __init__(self, cfg: Config, save_dir: Path = Path("saved_models")) -> None:
        self.cfg      = cfg
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.lstm_model        = LSTMModel(cfg)
        self.transformer_model = TransformerModel(cfg)
        self.gbm_model         = GBMModel(cfg)
        self.ensemble_model    = EnsembleModel(cfg)

        self._metrics: Dict[str, Any] = {}

    # ──────────────────────────────────────────────────────────────────────────
    # Main entry-point
    # ──────────────────────────────────────────────────────────────────────────

    def train_all(
        self,
        # Sequential data (for LSTM / Transformer)
        X_seq_train: np.ndarray, y_seq_train: np.ndarray,
        X_seq_val:   np.ndarray, y_seq_val:   np.ndarray,
        X_seq_test:  np.ndarray, y_seq_test:  np.ndarray,
        # Flat data (for GBM)
        X_flat_train: np.ndarray, y_flat_train: np.ndarray,
        X_flat_val:   np.ndarray, y_flat_val:   np.ndarray,
        X_flat_test:  np.ndarray, y_flat_test:  np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Full training pipeline. Returns metrics dict."""

        log.info("=" * 60)
        log.info("Starting full model training pipeline")
        log.info("=" * 60)

        # ── 1. LSTM ──────────────────────────────────────────────────────────
        log.info("[1/4] Training LSTM model …")
        t0 = time.time()
        lstm_history = self.lstm_model.fit(X_seq_train, y_seq_train, X_seq_val, y_seq_val)
        log.info("LSTM trained in %.1f s", time.time() - t0)
        self.lstm_model.save(self.save_dir / "lstm.pt")

        # ── 2. Transformer ───────────────────────────────────────────────────
        log.info("[2/4] Training Transformer model …")
        t0 = time.time()
        tf_history = self.transformer_model.fit(X_seq_train, y_seq_train, X_seq_val, y_seq_val)
        log.info("Transformer trained in %.1f s", time.time() - t0)
        self.transformer_model.save(self.save_dir / "transformer.pt")

        # ── 3. GBM ───────────────────────────────────────────────────────────
        log.info("[3/4] Training GBM model …")
        t0 = time.time()
        gbm_history = self.gbm_model.fit(
            X_flat_train, y_flat_train, X_flat_val, y_flat_val, feature_names
        )
        log.info("GBM trained in %.1f s", time.time() - t0)
        self.gbm_model.save(self.save_dir / "gbm.pkl")

        # ── 4. Ensemble ──────────────────────────────────────────────────────
        log.info("[4/4] Training Ensemble meta-learner …")
        val_preds = self._get_base_preds(X_seq_val, X_flat_val)
        test_preds = self._get_base_preds(X_seq_test, X_flat_test)

        # Align y targets (sequences may differ in length from flat data)
        y_val_ens  = self._align_labels(y_seq_val, y_flat_val)
        y_test_ens = self._align_labels(y_seq_test, y_flat_test)

        train_preds = self._get_base_preds(X_seq_train, X_flat_train)
        y_train_ens = self._align_labels(y_seq_train, y_flat_train)

        self.ensemble_model.fit(train_preds, y_train_ens, val_preds, y_val_ens)
        self.ensemble_model.save(self.save_dir / "ensemble.pkl")

        # ── 5. Evaluate ──────────────────────────────────────────────────────
        log.info("Evaluating on test set …")
        self._metrics = self._evaluate_all(
            test_preds, y_test_ens,
            X_seq_test, y_seq_test,
            X_flat_test, y_flat_test,
        )
        self._log_metrics()

        return self._metrics

    # ──────────────────────────────────────────────────────────────────────────

    def _get_base_preds(
        self, X_seq: np.ndarray, X_flat: np.ndarray
    ) -> Dict[str, np.ndarray]:
        lstm_proba = self.lstm_model.predict_proba(X_seq)
        tf_proba   = self.transformer_model.predict_proba(X_seq)
        gbm_proba  = self.gbm_model.predict_proba(X_flat)

        # Align lengths (take the min)
        n = min(len(lstm_proba), len(tf_proba), len(gbm_proba))
        return {
            "lstm":        lstm_proba[-n:],
            "transformer": tf_proba[-n:],
            "gbm":         gbm_proba[-n:],
        }

    @staticmethod
    def _align_labels(*arrays: np.ndarray) -> np.ndarray:
        n = min(len(a) for a in arrays)
        return arrays[0][-n:]

    def _evaluate_all(
        self,
        base_preds: Dict[str, np.ndarray],
        y_test:     np.ndarray,
        X_seq_test: np.ndarray, y_seq_test: np.ndarray,
        X_flat_test: np.ndarray, y_flat_test: np.ndarray,
    ) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}

        # Per-model evaluation
        n = len(y_test)
        for name, probs in base_preds.items():
            preds  = probs.argmax(axis=1)
            yt     = y_test[-len(preds):]
            metrics[name] = self._score(yt, preds, probs)

        # Ensemble evaluation
        ens_probs = self.ensemble_model.predict_proba(base_preds)
        ens_preds = ens_probs.argmax(axis=1)
        yt_ens    = y_test[-len(ens_preds):]
        metrics["ensemble"] = self._score(yt_ens, ens_preds, ens_probs)

        return metrics

    @staticmethod
    def _score(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
        try:
            auc = roc_auc_score(y_true, proba[:, 1]) if proba.shape[1] == 2 else float("nan")
        except Exception:
            auc = float("nan")
        return {
            "accuracy":  round(accuracy_score(y_true, y_pred), 4),
            "f1":        round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
            "precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
            "recall":    round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
            "roc_auc":   round(auc, 4),
        }

    def _log_metrics(self) -> None:
        log.info("─" * 60)
        log.info("%-15s  %8s  %8s  %8s  %8s", "Model", "Accuracy", "F1", "Precision", "ROC-AUC")
        log.info("─" * 60)
        for name, m in self._metrics.items():
            log.info(
                "%-15s  %8.4f  %8.4f  %8.4f  %8.4f",
                name, m["accuracy"], m["f1"], m["precision"], m["roc_auc"],
            )
        log.info("─" * 60)

    @property
    def metrics(self) -> Dict[str, Any]:
        return self._metrics
