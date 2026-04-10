"""
GBMModel
========
Gradient Boosting Machine wrapper supporting LightGBM, XGBoost, and CatBoost.
Operates on flat (non-sequential) 2-D feature matrices.

Also includes SHAP-based feature importance for explainability.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class GBMModel:
    """
    Unified wrapper for gradient boosting classifiers.

    fit(X_train, y_train, X_val, y_val, feature_names=None)
    predict_proba(X) → (n_samples, 2) probabilities
    feature_importance(X=None) → dict of feature → importance
    save(path) / load(path)
    """

    def __init__(self, cfg: Any) -> None:
        self.cfg  = cfg
        self.model: Any = None
        self._library: str = str(cfg.models.gbm.get("library", "lightgbm"))
        self._feature_names: List[str] = []

        gbm_cfg = cfg.models.gbm
        self._params = {
            "n_estimators":     int(gbm_cfg.get("n_estimators", 1000)),
            "max_depth":        int(gbm_cfg.get("max_depth", 6)),
            "learning_rate":    float(gbm_cfg.get("learning_rate", 0.05)),
            "subsample":        float(gbm_cfg.get("subsample", 0.8)),
            "colsample_bytree": float(gbm_cfg.get("colsample_bytree", 0.8)),
            "early_stopping":   int(gbm_cfg.get("early_stopping_rounds", 50)),
            "num_leaves":       int(gbm_cfg.get("num_leaves", 63)),
        }

    # ──────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if feature_names:
            self._feature_names = feature_names

        if self._library == "lightgbm":
            return self._fit_lgbm(X_train, y_train, X_val, y_val)
        elif self._library == "xgboost":
            return self._fit_xgb(X_train, y_train, X_val, y_val)
        elif self._library == "catboost":
            return self._fit_catboost(X_train, y_train, X_val, y_val)
        else:
            raise ValueError(f"Unknown GBM library: {self._library}")

    # ──────────────────────────────────────────────────────────────────────────

    def _fit_lgbm(self, X_tr, y_tr, X_val, y_val):
        if not LGBM_AVAILABLE:
            raise RuntimeError("lightgbm not installed.")

        n_classes = len(np.unique(y_tr))
        class_weight = "balanced"

        params = {
            "objective":       "binary" if n_classes == 2 else "multiclass",
            "num_class":       n_classes if n_classes > 2 else None,
            "metric":          "binary_logloss" if n_classes == 2 else "multi_logloss",
            "n_estimators":    self._params["n_estimators"],
            "max_depth":       self._params["max_depth"],
            "learning_rate":   self._params["learning_rate"],
            "subsample":       self._params["subsample"],
            "colsample_bytree":self._params["colsample_bytree"],
            "num_leaves":      self._params["num_leaves"],
            "class_weight":    class_weight,
            "n_jobs":          -1,
            "verbose":         -1,
            "random_state":    42,
        }
        params = {k: v for k, v in params.items() if v is not None}

        callbacks = [
            lgb.early_stopping(self._params["early_stopping"], verbose=False),
            lgb.log_evaluation(100),
        ]
        fn = self._feature_names if self._feature_names else None
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            feature_name=fn or "auto",
            callbacks=callbacks,
        )
        log.info("LightGBM trained | best_iteration=%d", self.model.best_iteration_)
        return {"best_iteration": self.model.best_iteration_}

    def _fit_xgb(self, X_tr, y_tr, X_val, y_val):
        if not XGB_AVAILABLE:
            raise RuntimeError("xgboost not installed.")
        n_classes = len(np.unique(y_tr))
        params = {
            "n_estimators":    self._params["n_estimators"],
            "max_depth":       self._params["max_depth"],
            "learning_rate":   self._params["learning_rate"],
            "subsample":       self._params["subsample"],
            "colsample_bytree":self._params["colsample_bytree"],
            "objective":       "binary:logistic" if n_classes == 2 else "multi:softprob",
            "num_class":       n_classes if n_classes > 2 else None,
            "eval_metric":     "logloss",
            "use_label_encoder": False,
            "random_state":    42,
            "n_jobs":          -1,
        }
        params = {k: v for k, v in params.items() if v is not None}
        self.model = xgb.XGBClassifier(**params)
        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=self._params["early_stopping"],
            verbose=100,
        )
        log.info("XGBoost trained | best_iteration=%d", self.model.best_iteration)
        return {"best_iteration": self.model.best_iteration}

    def _fit_catboost(self, X_tr, y_tr, X_val, y_val):
        if not CATBOOST_AVAILABLE:
            raise RuntimeError("catboost not installed.")
        params = {
            "iterations":     self._params["n_estimators"],
            "depth":          self._params["max_depth"],
            "learning_rate":  self._params["learning_rate"],
            "subsample":      self._params["subsample"],
            "early_stopping_rounds": self._params["early_stopping"],
            "random_seed":    42,
            "verbose":        100,
            "auto_class_weights": "Balanced",
        }
        self.model = cb.CatBoostClassifier(**params)
        self.model.fit(
            X_tr, y_tr,
            eval_set=(X_val, y_val),
            feature_names=self._feature_names or None,
        )
        log.info("CatBoost trained.")
        return {}

    # ──────────────────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        proba = self.model.predict_proba(X)
        if proba.shape[1] == 1:
            proba = np.hstack([1 - proba, proba])
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ──────────────────────────────────────────────────────────────────────────

    def feature_importance(self, X: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Return feature importances. Uses SHAP if X is provided."""
        if self.model is None:
            return {}

        if SHAP_AVAILABLE and X is not None:
            try:
                explainer   = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X[:500])
                if isinstance(shap_values, list):
                    importance = np.abs(shap_values[1]).mean(axis=0)
                else:
                    importance = np.abs(shap_values).mean(axis=0)
                names = self._feature_names or [f"f{i}" for i in range(len(importance))]
                return dict(sorted(zip(names, importance), key=lambda x: -x[1]))
            except Exception as exc:
                log.warning("SHAP failed: %s — falling back to built-in.", exc)

        # Built-in importance
        try:
            imp = self.model.feature_importances_
            names = self._feature_names or [f"f{i}" for i in range(len(imp))]
            return dict(sorted(zip(names, imp), key=lambda x: -x[1]))
        except AttributeError:
            return {}

    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "library": self._library,
                         "feature_names": self._feature_names}, f)
        log.info("GBM model saved to %s", path)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model           = data["model"]
        self._library        = data["library"]
        self._feature_names  = data.get("feature_names", [])
        log.info("GBM model loaded from %s", path)
