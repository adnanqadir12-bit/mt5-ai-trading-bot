"""
PerformanceTracker
==================
Real-time performance monitoring for the live trading bot.
Tracks trades, equity curve, and computes rolling metrics.
Persists a JSON snapshot every N trades for dashboarding.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)


class PerformanceTracker:
    """Tracks live trading performance and exposes key metrics."""

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        results_dir:     Path  = Path("results"),
        snapshot_every:  int   = 10,
    ) -> None:
        self.initial_balance = initial_balance
        self.balance         = initial_balance
        self.results_dir     = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_every  = snapshot_every

        self._pnls:       List[float]    = []
        self._equity:     List[float]    = [initial_balance]
        self._timestamps: List[datetime] = [datetime.now(timezone.utc)]
        self._wins:       int = 0
        self._losses:     int = 0

    # ──────────────────────────────────────────────────────────────────────────

    def record_trade(self, pnl: float, timestamp: Optional[datetime] = None) -> None:
        self.balance += pnl
        self._pnls.append(pnl)
        self._equity.append(self.balance)
        self._timestamps.append(timestamp or datetime.now(timezone.utc))
        if pnl > 0:
            self._wins += 1
        else:
            self._losses += 1

        if len(self._pnls) % self.snapshot_every == 0:
            self._save_snapshot()

    def get_metrics(self) -> Dict[str, Any]:
        if not self._pnls:
            return {"trades": 0, "balance": self.balance}

        pnls   = np.array(self._pnls)
        equity = np.array(self._equity)
        n      = len(pnls)
        wins   = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        # Drawdown
        peak  = np.maximum.accumulate(equity)
        dd    = (equity - peak) / peak
        max_dd= float(dd.min()) * 100

        # Returns
        rets    = np.diff(equity) / equity[:-1]
        sharpe  = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252)) if len(rets) > 1 else 0.0

        return {
            "trades":          n,
            "balance":         round(self.balance, 2),
            "total_return_pct":round((self.balance - self.initial_balance) / self.initial_balance * 100, 2),
            "win_rate":        round(self._wins / max(n, 1), 4),
            "profit_factor":   round(abs(wins.sum()) / (abs(losses.sum()) + 1e-9), 3),
            "expectancy":      round(float(pnls.mean()), 4),
            "sharpe":          round(sharpe, 3),
            "max_drawdown_pct":round(max_dd, 2),
            "avg_win":         round(float(wins.mean()) if len(wins) else 0, 4),
            "avg_loss":        round(float(losses.mean()) if len(losses) else 0, 4),
            "consecutive_wins":   self._max_streak(pnls > 0),
            "consecutive_losses": self._max_streak(pnls <= 0),
        }

    @staticmethod
    def _max_streak(mask: np.ndarray) -> int:
        max_s = cur_s = 0
        for v in mask:
            cur_s = cur_s + 1 if v else 0
            max_s = max(max_s, cur_s)
        return max_s

    def _save_snapshot(self) -> None:
        snap = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics":   self.get_metrics(),
        }
        path = self.results_dir / "performance.json"
        with open(path, "w") as f:
            json.dump(snap, f, indent=2)
        log.debug("Performance snapshot saved to %s", path)

    def log_summary(self) -> None:
        m = self.get_metrics()
        log.info(
            "Performance | Trades: %d | WR: %.1f%% | Balance: %.2f | "
            "Return: %.1f%% | DD: %.1f%% | Sharpe: %.2f | PF: %.2f",
            m["trades"], m.get("win_rate", 0) * 100,
            m["balance"], m.get("total_return_pct", 0),
            m.get("max_drawdown_pct", 0), m.get("sharpe", 0),
            m.get("profit_factor", 0),
        )
