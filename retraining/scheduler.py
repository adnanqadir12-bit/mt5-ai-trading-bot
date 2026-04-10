"""
RetrainingScheduler
===================
Manages periodic model retraining to keep models adapted to evolving
market conditions.

Strategies
----------
* Schedule-based  — retrain weekly / monthly (configurable)
* Performance-triggered — retrain if win-rate drops below threshold
* Incremental — fine-tune existing models on recent data (fewer epochs)
* Full retrain — rebuild models from scratch monthly
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..config.settings import Config
from ..utils.metrics import PerformanceTracker

log = logging.getLogger(__name__)


class RetrainingScheduler:
    """
    Tracks time and performance and triggers retraining when due.

    Parameters
    ----------
    cfg            : Config
    train_fn       : Callable[[], None]
                      Runs a full training pipeline (rebuilds models from scratch).
    fine_tune_fn   : Callable[[int], None]
                      Runs incremental training with *n_epochs* epochs.
    perf_tracker   : PerformanceTracker — provides live win-rate etc.
    """

    _SCHEDULE_DELTAS = {
        "daily":   timedelta(days=1),
        "weekly":  timedelta(weeks=1),
        "monthly": timedelta(days=30),
    }

    def __init__(
        self,
        cfg:          Config,
        train_fn:     Callable[[], None],
        fine_tune_fn: Callable[[int], None],
        perf_tracker: PerformanceTracker,
        model_dir:    Path = Path("saved_models"),
    ) -> None:
        self.cfg          = cfg
        self.train_fn     = train_fn
        self.fine_tune_fn = fine_tune_fn
        self.perf         = perf_tracker
        self.model_dir    = Path(model_dir)

        rt = cfg.retraining
        self.enabled:          bool  = bool(rt.get("enabled", True))
        self.schedule:         str   = str(rt.get("schedule", "weekly"))
        self.min_new_samples:  int   = int(rt.get("min_new_samples", 500))
        self.perf_threshold:   float = float(rt.get("performance_threshold", 0.48))
        self.full_monthly:     bool  = bool(rt.get("full_retrain_monthly", True))
        self.incr_epochs:      int   = int(rt.get("incremental_epochs", 20))

        self._last_retrain:    datetime = datetime.now(timezone.utc)
        self._last_full_train: datetime = datetime.now(timezone.utc)
        self._new_samples:     int      = 0
        self._is_retraining:   bool     = False

    # ──────────────────────────────────────────────────────────────────────────

    def record_new_bar(self) -> None:
        """Call once per new bar to increment sample counter."""
        self._new_samples += 1

    def check_and_retrain(self) -> bool:
        """
        Check all retraining conditions. Trigger retraining if any are met.
        Returns True if retraining was triggered.
        """
        if not self.enabled or self._is_retraining:
            return False

        triggered = False
        reason    = ""

        # 1. Performance degradation
        metrics = self.perf.get_metrics()
        win_rate = metrics.get("win_rate", 1.0)
        if metrics.get("trades", 0) >= 20 and win_rate < self.perf_threshold:
            triggered = True
            reason    = f"Win-rate {win_rate:.2%} below threshold {self.perf_threshold:.2%}"

        # 2. Schedule-based
        delta = self._SCHEDULE_DELTAS.get(self.schedule, timedelta(weeks=1))
        if datetime.now(timezone.utc) - self._last_retrain >= delta:
            if self._new_samples >= self.min_new_samples:
                triggered = True
                reason    = f"Scheduled ({self.schedule}) | new samples: {self._new_samples}"

        if not triggered:
            return False

        # 3. Decide full vs incremental
        full_due = (
            self.full_monthly and
            datetime.now(timezone.utc) - self._last_full_train >= timedelta(days=30)
        )

        self._is_retraining = True
        try:
            if full_due:
                log.info("FULL RETRAIN triggered | reason: %s", reason)
                self.train_fn()
                self._last_full_train = datetime.now(timezone.utc)
            else:
                log.info("INCREMENTAL RETRAIN triggered | reason: %s", reason)
                self.fine_tune_fn(self.incr_epochs)

            self._last_retrain = datetime.now(timezone.utc)
            self._new_samples  = 0
            self._save_retrain_log(reason, full=full_due)

        except Exception as exc:
            log.error("Retraining failed: %s", exc)
        finally:
            self._is_retraining = False

        return True

    # ──────────────────────────────────────────────────────────────────────────

    def _save_retrain_log(self, reason: str, full: bool) -> None:
        path = self.model_dir / "retrain_log.txt"
        with open(path, "a") as f:
            f.write(
                f"{datetime.now(timezone.utc).isoformat()} | "
                f"{'FULL' if full else 'INCREMENTAL'} | {reason}\n"
            )

    def time_until_next_retrain(self) -> float:
        """Return seconds until next scheduled retrain."""
        delta = self._SCHEDULE_DELTAS.get(self.schedule, timedelta(weeks=1))
        elapsed = datetime.now(timezone.utc) - self._last_retrain
        remaining = delta - elapsed
        return max(0.0, remaining.total_seconds())
