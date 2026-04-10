"""
EnsembleModel
=============
Combines predictions from LSTM, Transformer, and GBM into a single signal.

Supported methods
-----------------
* stacking  — trains a meta-learner (Ridge / Logistic / LightGBM) on hold-out
              out-of-fold (OOF) predictions from each base model.
* voting    — weighted average of class probabilities.
* blending  — simpler stacking using a single validation split.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)


class EnsembleModel:
    """
    Meta-learner that stacks / blends predictions from base models.

    Usage
    -----
    ensemble = EnsembleModel(cfg)
    ensemble.fit(base_preds_train, y_train, base_preds_val, y_val)
    final_prob = ensemble.predict_proba(base_preds_test)  # (N, 2)
    """

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self._method: str     = str(cfg.models.ensemble.get("method", "stacking"))
        self._meta:   str     = str(cfg.models.ensemble.get("meta_learner", "ridge"))
        self._weights: Dict   = {}

        # Voting weights
        w = cfg.models.ensemble.get("weights", {})
        if hasattr(w, "as_dict"):
            self._weights = w.as_dict()
        elif isinstance(w, dict):
            self._weights = w
        else:
            self._weights = {"lstm": 0.40, "transformer": 0.35, "gbm": 0.25}

        self.meta_model: Any = None
        self._meta_scaler = StandardScaler()
        self._n_base: int = 0

    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        base_preds: Dict[str, np.ndarray],   # {model_name: (N, 2) probs}
        y:          np.ndarray,
        val_preds:  Optional[Dict[str, np.ndarray]] = None,
        y_val:      Optional[np.ndarray] = None,
    ) -> None:
        model_names = list(base_preds.keys())
        self._n_base = len(model_names)

        if self._method == "voting":
            log.info("Ensemble: weighted voting (no meta-learner training needed).")
            return

        # Build meta-features matrix
        X_meta = self._concat_preds(base_preds, model_names)

        if self._method == "stacking" and val_preds is not None and y_val is not None:
            X_val_meta = self._concat_preds(val_preds, model_names)
            X_fit = np.vstack([X_meta, X_val_meta])
            y_fit = np.concatenate([y, y_val])
        else:
            X_fit, y_fit = X_meta, y

        X_fit = self._meta_scaler.fit_transform(X_fit)
        self.meta_model = self._build_meta_learner()
        self.meta_model.fit(X_fit, y_fit)
        log.info("Ensemble meta-learner (%s) trained on %d samples.", self._meta, len(y_fit))

    def fit_oof(
        self,
        base_preds_list: List[Dict[str, np.ndarray]],  # list of fold OOF preds
        y_list:          List[np.ndarray],
    ) -> None:
        """Fit using K-fold out-of-fold predictions for more rigorous stacking."""
        model_names = list(base_preds_list[0].keys())
        X_oof = np.vstack([self._concat_preds(p, model_names) for p in base_preds_list])
        y_oof = np.concatenate(y_list)
        X_oof = self._meta_scaler.fit_transform(X_oof)
        self.meta_model = self._build_meta_learner()
        self.meta_model.fit(X_oof, y_oof)
        log.info("Ensemble meta-learner (OOF stacking) trained on %d samples.", len(y_oof))

    # ──────────────────────────────────────────────────────────────────────────

    def predict_proba(self, base_preds: Dict[str, np.ndarray]) -> np.ndarray:
        model_names = list(base_preds.keys())

        if self._method == "voting":
            return self._weighted_vote(base_preds)

        if self.meta_model is None:
            log.warning("Meta-learner not fitted — falling back to equal-weight voting.")
            return self._weighted_vote(base_preds)

        X = self._concat_preds(base_preds, model_names)
        X = self._meta_scaler.transform(X)
        return self.meta_model.predict_proba(X)

    def predict(self, base_preds: Dict[str, np.ndarray]) -> np.ndarray:
        return self.predict_proba(base_preds).argmax(axis=1)

    # ──────────────────────────────────────────────────────────────────────────

    def _weighted_vote(self, base_preds: Dict[str, np.ndarray]) -> np.ndarray:
        total_weight = 0.0
        agg = None
        for name, probs in base_preds.items():
            w = self._weights.get(name, 1.0 / len(base_preds))
            agg = probs * w if agg is None else agg + probs * w
            total_weight += w
        return agg / total_weight if total_weight > 0 else agg

    @staticmethod
    def _concat_preds(preds: Dict[str, np.ndarray], names: List[str]) -> np.ndarray:
        """Stack each model's (N, 2) proba into (N, 2*M) meta-features."""
        return np.hstack([preds[n] for n in names if n in preds])

    def _build_meta_learner(self) -> Any:
        if self._meta == "ridge":
            base = RidgeClassifier(alpha=1.0, class_weight="balanced")
            return CalibratedClassifierCV(base, cv=3, method="sigmoid")
        elif self._meta == "logistic":
            return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        elif self._meta == "lightgbm":
            try:
                import lightgbm as lgb
                return lgb.LGBMClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.05,
                    class_weight="balanced", verbose=-1, random_state=42,
                )
            except ImportError:
                log.warning("LightGBM unavailable for meta-learner — using Logistic.")
                return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        else:
            raise ValueError(f"Unknown meta learner: {self._meta}")

    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "meta_model":   self.meta_model,
                "meta_scaler":  self._meta_scaler,
                "method":       self._method,
                "meta":         self._meta,
                "weights":      self._weights,
            }, f)
        log.info("Ensemble saved to %s", path)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.meta_model    = data["meta_model"]
        self._meta_scaler  = data["meta_scaler"]
        self._method       = data["method"]
        self._meta         = data["meta"]
        self._weights      = data["weights"]
        log.info("Ensemble loaded from %s", path)
