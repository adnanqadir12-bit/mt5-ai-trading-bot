"""
Backtester
==========
Event-driven backtester with:
  - Realistic spread, commission and slippage simulation
  - Walk-forward analysis
  - Monte Carlo simulation for equity curve confidence intervals
  - Comprehensive performance metrics (Sharpe, Sortino, Calmar, Profit Factor)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config.settings import Config

log = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    idx:        int
    direction:  int
    entry:      float
    exit:       float   = 0.0
    sl:         float   = 0.0
    tp:         float   = 0.0
    lot_size:   float   = 0.01
    pnl:        float   = 0.0
    status:     str     = "open"   # hit_tp | hit_sl | end
    entry_bar:  int     = 0
    exit_bar:   int     = 0


@dataclass
class BacktestResult:
    trades:          List[BacktestTrade]
    equity_curve:    np.ndarray
    metrics:         Dict[str, float]
    symbol:          str     = ""
    period:          str     = ""


class Backtester:
    """
    Parameters
    ----------
    cfg            : Config
    signal_fn      : Callable[[pd.DataFrame], int]
                       Takes a DataFrame slice up to bar i, returns:
                       1=buy, -1=sell, 0=hold
    position_size_fn: optional callable that returns lot_size given the df slice
    """

    def __init__(
        self,
        cfg:              Config,
        signal_fn:        Callable[[pd.DataFrame], Tuple[int, float, float, float]],
        position_size_fn: Optional[Callable] = None,
    ) -> None:
        self.cfg = cfg
        self.signal_fn = signal_fn
        self.pos_size_fn = position_size_fn

        bt = cfg.backtesting
        self.initial_balance: float = float(bt.get("initial_balance", 10_000.0))
        self.commission:      float = float(bt.get("commission_pct", 0.0002))
        self.slippage_pips:   float = float(bt.get("slippage_pips", 1.0))
        self.spread_pips:     float = float(bt.get("spread_pips", 2.0))

    # ──────────────────────────────────────────────────────────────────────────
    # Main backtest
    # ──────────────────────────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        symbol: str = "XAUUSD",
        warmup: int = 100,
    ) -> BacktestResult:
        """
        Run a full backtest on *df*.

        signal_fn receives df.iloc[:i+1] and returns (direction, sl_price, tp_price, lot_size).
        """
        balance  = self.initial_balance
        equity   = [balance]
        trades:  List[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None
        pip_val = self._pip_value(symbol)
        spread  = self.spread_pips * pip_val
        slip    = self.slippage_pips * pip_val

        for i in range(warmup, len(df)):
            row  = df.iloc[i]
            high = float(row["high"])
            low  = float(row["low"])
            close= float(row["close"])

            # ── Manage open trade ──
            if open_trade is not None:
                hit_tp = hit_sl = False
                if open_trade.direction == 1:
                    hit_tp = high >= open_trade.tp > 0
                    hit_sl = low  <= open_trade.sl > 0
                else:
                    hit_tp = low  <= open_trade.tp > 0
                    hit_sl = high >= open_trade.sl > 0

                if hit_sl and hit_tp:
                    # Assume SL hit first (conservative)
                    exit_price = open_trade.sl
                    open_trade.status = "hit_sl"
                elif hit_tp:
                    exit_price = open_trade.tp
                    open_trade.status = "hit_tp"
                elif hit_sl:
                    exit_price = open_trade.sl
                    open_trade.status = "hit_sl"
                else:
                    exit_price = None

                if exit_price is not None:
                    open_trade.exit     = exit_price
                    open_trade.exit_bar = i
                    pnl = self._calc_pnl(open_trade, pip_val)
                    balance += pnl
                    open_trade.pnl = pnl
                    trades.append(open_trade)
                    open_trade = None
                    equity.append(balance)
                    continue

            equity.append(balance)

            # ── New signal ──
            if open_trade is None:
                try:
                    direction, sl_price, tp_price, lot = self.signal_fn(df.iloc[:i+1])
                except Exception as exc:
                    log.debug("signal_fn error at bar %d: %s", i, exc)
                    continue

                if direction == 0:
                    continue

                # Apply spread and slippage to entry
                if direction == 1:
                    entry = close + spread / 2 + slip
                else:
                    entry = close - spread / 2 - slip

                open_trade = BacktestTrade(
                    idx=len(trades), direction=direction,
                    entry=entry, sl=sl_price, tp=tp_price,
                    lot_size=lot, entry_bar=i,
                )

        # Close any remaining position at last bar
        if open_trade is not None:
            open_trade.exit     = float(df.iloc[-1]["close"])
            open_trade.exit_bar = len(df) - 1
            open_trade.status   = "end"
            pnl = self._calc_pnl(open_trade, pip_val)
            balance += pnl
            open_trade.pnl = pnl
            trades.append(open_trade)

        equity_arr = np.array(equity)
        metrics    = self._compute_metrics(trades, equity_arr)

        log.info(
            "Backtest %s | %d trades | Win: %.1f%% | Return: %.1f%% | Sharpe: %.2f",
            symbol, len(trades),
            metrics.get("win_rate", 0) * 100,
            metrics.get("total_return_pct", 0),
            metrics.get("sharpe", 0),
        )

        return BacktestResult(trades=trades, equity_curve=equity_arr,
                              metrics=metrics, symbol=symbol)

    # ──────────────────────────────────────────────────────────────────────────
    # Walk-forward analysis
    # ──────────────────────────────────────────────────────────────────────────

    def walk_forward(
        self,
        df:           pd.DataFrame,
        train_fn:     Callable[[pd.DataFrame], None],
        symbol:       str = "XAUUSD",
    ) -> List[BacktestResult]:
        """
        Expanding / rolling walk-forward.

        train_fn(train_df) — called each window to retrain the model.
        signal_fn is called on the out-of-sample window.
        """
        wf_cfg       = self.cfg.backtesting.walk_forward
        train_bars   = int(wf_cfg.get("train_periods", 252))
        test_bars    = int(wf_cfg.get("test_periods", 63))
        step_bars    = int(wf_cfg.get("step_periods", 21))

        results: List[BacktestResult] = []
        start = 0

        while start + train_bars + test_bars <= len(df):
            train_df = df.iloc[start : start + train_bars]
            test_df  = df.iloc[start + train_bars : start + train_bars + test_bars]

            log.info(
                "WF window %s–%s | train=%d test=%d",
                train_df.index[0], test_df.index[-1], len(train_df), len(test_df),
            )

            try:
                train_fn(train_df)
                result = self.run(test_df, symbol, warmup=0)
                result.period = f"{train_df.index[0].date()}–{test_df.index[-1].date()}"
                results.append(result)
            except Exception as exc:
                log.warning("WF window failed: %s", exc)

            start += step_bars

        log.info("Walk-forward complete: %d windows", len(results))
        return results

    # ──────────────────────────────────────────────────────────────────────────
    # Monte Carlo
    # ──────────────────────────────────────────────────────────────────────────

    def monte_carlo(
        self,
        trades: List[BacktestTrade],
        n_sim: int = 1000,
        confidence: float = 0.95,
    ) -> Dict[str, float]:
        """
        Randomly shuffle trade P&Ls and recompute final equity N times.
        Returns confidence interval bounds for ending equity.
        """
        pnls = np.array([t.pnl for t in trades])
        if len(pnls) == 0:
            return {}

        rng = np.random.default_rng(42)
        final_equities = []

        for _ in range(n_sim):
            shuffled = rng.choice(pnls, size=len(pnls), replace=True)
            final_equities.append(self.initial_balance + shuffled.sum())

        final_equities = np.array(final_equities)
        alpha = 1 - confidence
        return {
            "mc_mean":   round(float(final_equities.mean()), 2),
            "mc_median": round(float(np.median(final_equities)), 2),
            "mc_lower":  round(float(np.percentile(final_equities, alpha / 2 * 100)), 2),
            "mc_upper":  round(float(np.percentile(final_equities, (1 - alpha / 2) * 100)), 2),
            "mc_prob_profit": round(float((final_equities > self.initial_balance).mean()), 4),
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Metrics
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        trades: List[BacktestTrade],
        equity: np.ndarray,
    ) -> Dict[str, float]:
        if not trades:
            return {"trades": 0}

        pnls  = np.array([t.pnl for t in trades])
        wins  = pnls[pnls > 0]
        losses= pnls[pnls <= 0]

        total_return = (equity[-1] - equity[0]) / equity[0] * 100

        # Drawdown
        peak = np.maximum.accumulate(equity)
        dd   = (equity - peak) / peak
        max_dd = float(dd.min())

        # Daily returns (assume each bar ≈ 1 period)
        rets = np.diff(equity) / equity[:-1]
        sharpe  = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252)) if len(rets) > 1 else 0.0
        neg_ret = rets[rets < 0]
        sortino = float(np.mean(rets) / (np.std(neg_ret) + 1e-9) * np.sqrt(252)) if len(neg_ret) > 0 else 0.0
        calmar  = float(total_return / abs(max_dd * 100 + 1e-9))

        profit_factor = float(abs(wins.sum()) / (abs(losses.sum()) + 1e-9))
        expectancy    = float(pnls.mean())

        return {
            "trades":          len(trades),
            "win_rate":        round(len(wins) / max(len(pnls), 1), 4),
            "total_return_pct":round(total_return, 2),
            "profit_factor":   round(profit_factor, 3),
            "expectancy":      round(expectancy, 4),
            "sharpe":          round(sharpe, 3),
            "sortino":         round(sortino, 3),
            "calmar":          round(calmar, 3),
            "max_drawdown_pct":round(max_dd * 100, 2),
            "avg_win":         round(float(wins.mean()) if len(wins) else 0, 4),
            "avg_loss":        round(float(losses.mean()) if len(losses) else 0, 4),
            "final_balance":   round(float(equity[-1]), 2),
        }

    @staticmethod
    def _calc_pnl(trade: BacktestTrade, pip_val: float) -> float:
        price_diff = (trade.exit - trade.entry) * trade.direction
        # Rough P&L in account currency (assumes 100k per lot for forex)
        return price_diff / pip_val * pip_val * trade.lot_size * 10

    @staticmethod
    def _pip_value(symbol: str) -> float:
        if "JPY" in symbol or symbol in ("XAUUSD", "XAGUSD"):
            return 0.01
        return 0.0001
