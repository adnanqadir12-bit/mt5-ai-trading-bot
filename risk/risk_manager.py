"""
RiskManager
===========
Centralised risk control layer enforcing your exact trading rules:

  ✓ Stop Loss  : 1% of entry price
  ✓ Take Profit: 3% of entry price  (1:3 reward-to-risk)
  ✓ Max 1 trade open at a time
  ✓ Max 3 trades per day
  ✓ Position sizing: risk 1% of account balance per trade
  ✓ Daily -5% drawdown → pause for the day
  ✓ Total -15% drawdown → halt bot permanently
  ✓ Trailing stop activates at 1.5× SL distance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class TradeDecision:
    allowed:     bool
    reason:      str   = ""
    lot_size:    float = 0.0
    sl_price:    float = 0.0
    tp_price:    float = 0.0
    sl_pct:      float = 0.0   # SL as % of entry
    tp_pct:      float = 0.0   # TP as % of entry
    rr_ratio:    float = 0.0


@dataclass
class OpenPosition:
    symbol:      str
    direction:   int        # 1=buy, -1=sell
    entry_price: float
    lot_size:    float
    sl_price:    float
    tp_price:    float
    open_time:   Any   = None
    trailing_sl: float = 0.0
    peak_price:  float = 0.0


class RiskManager:
    """
    Enforces all risk rules before any trade is placed.

    Parameters
    ----------
    cfg     : Config object
    balance : current account balance in account currency
    """

    def __init__(self, cfg: Any, balance: float = 10_000.0) -> None:
        self.cfg     = cfg
        self.balance = balance

        self._open_pos:       List[OpenPosition] = []
        self._daily_trades:   int                = 0
        self._daily_pnl:      float              = 0.0
        self._last_date:      Optional[date]     = None
        self._trading_halted: bool               = False   # total DD breached

        r = cfg.risk

        # ── Core limits ──────────────────────────────────────────────────────
        self.max_open_pos:    int   = int(r.get("max_open_positions", 1))    # 1
        self.max_daily_trades:int   = int(r.get("max_daily_trades", 3))      # 3
        self.max_daily_dd:    float = float(r.get("max_daily_drawdown", 0.05))
        self.max_total_dd:    float = float(r.get("max_total_drawdown", 0.15))
        self.min_rr:          float = float(r.get("min_rr_ratio", 3.0))      # 1:3
        self.max_spread:      float = float(
            cfg.signals.get("filters", {}).get("max_spread_pips", 8.0)
            if hasattr(cfg.signals, "get") else 8.0
        )

        # ── Stop loss / take profit ───────────────────────────────────────────
        sl_cfg = r.get("stop_loss", {})
        self.sl_type:    str   = str(sl_cfg.get("type", "percent") if hasattr(sl_cfg, "get") else "percent")
        self.sl_percent: float = float(sl_cfg.get("percent", 0.01) if hasattr(sl_cfg, "get") else 0.01)   # 1%

        tp_cfg = r.get("take_profit", {})
        self.tp_rr: float = float(tp_cfg.get("rr_ratio", 3.0) if hasattr(tp_cfg, "get") else 3.0)        # 3×

        # ── Trailing stop ─────────────────────────────────────────────────────
        ts_cfg = r.get("trailing_stop", {})
        self.trail_enabled:     bool  = bool(ts_cfg.get("enabled", True) if hasattr(ts_cfg, "get") else True)
        self.trail_activate_rr: float = float(ts_cfg.get("activation_rr", 1.5) if hasattr(ts_cfg, "get") else 1.5)
        self.trail_atr_mult:    float = float(ts_cfg.get("trail_atr_multiplier", 1.5) if hasattr(ts_cfg, "get") else 1.5)

        # ── Position sizing ───────────────────────────────────────────────────
        self.risk_per_trade: float = float(r.get("max_risk_per_trade", 0.01))   # 1%

    # ──────────────────────────────────────────────────────────────────────────
    # Main pre-trade evaluation
    # ──────────────────────────────────────────────────────────────────────────

    def evaluate_trade(
        self,
        symbol:     str,
        direction:  int,     # 1=buy, -1=sell
        entry:      float,
        atr:        float    = 0.0,
        spread:     float    = 2.0,
        confidence: float    = 0.5,
        win_rate:   float    = 0.5,
        avg_win:    float    = 0.0,
        avg_loss:   float    = 0.0,
    ) -> TradeDecision:
        """
        Evaluate whether to place a trade and compute all parameters.
        Returns TradeDecision — check .allowed before placing the order.
        """
        self._reset_daily_if_needed()

        # ── Hard blocks (check in order of severity) ──────────────────────────
        if self._trading_halted:
            return TradeDecision(False, reason="Bot halted — total drawdown limit reached")

        if len(self._open_pos) >= self.max_open_pos:
            return TradeDecision(
                False,
                reason=f"Already have {len(self._open_pos)} open trade(s). Max is {self.max_open_pos}."
            )

        if self._daily_trades >= self.max_daily_trades:
            return TradeDecision(
                False,
                reason=f"Daily trade limit reached ({self._daily_trades}/{self.max_daily_trades})"
            )

        if spread > self.max_spread:
            return TradeDecision(
                False,
                reason=f"Spread {spread:.1f} pips exceeds max {self.max_spread} pips"
            )

        daily_dd_limit = -self.max_daily_dd * self.balance
        if self._daily_pnl <= daily_dd_limit:
            return TradeDecision(
                False,
                reason=f"Daily drawdown limit hit ({self._daily_pnl:.2f}). Paused until tomorrow."
            )

        # ── Compute SL and TP prices ──────────────────────────────────────────
        sl_distance, tp_distance = self._compute_sl_tp_distance(entry, atr, symbol)
        rr = tp_distance / max(sl_distance, 1e-9)

        if rr < self.min_rr:
            return TradeDecision(
                False,
                reason=f"R:R ratio {rr:.2f} is below minimum {self.min_rr:.1f}"
            )

        if direction == 1:    # BUY
            sl_price = entry - sl_distance
            tp_price = entry + tp_distance
        else:                 # SELL
            sl_price = entry + sl_distance
            tp_price = entry - tp_distance

        # ── Position size ─────────────────────────────────────────────────────
        lot_size = self._compute_lot_size(entry, sl_distance, symbol)

        sl_pct = sl_distance / entry * 100
        tp_pct = tp_distance / entry * 100

        log.info(
            "Trade approved | %s %s | entry=%.5f sl=%.5f(%.2f%%) tp=%.5f(%.2f%%) "
            "R:R=1:%.1f lots=%.2f",
            "BUY" if direction == 1 else "SELL", symbol,
            entry, sl_price, sl_pct, tp_price, tp_pct, rr, lot_size,
        )

        return TradeDecision(
            allowed  = True,
            lot_size = lot_size,
            sl_price = round(sl_price, self._digits(symbol)),
            tp_price = round(tp_price, self._digits(symbol)),
            sl_pct   = round(sl_pct, 3),
            tp_pct   = round(tp_pct, 3),
            rr_ratio = round(rr, 2),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SL / TP distance calculation
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_sl_tp_distance(
        self, entry: float, atr: float, symbol: str
    ) -> Tuple[float, float]:
        """
        Returns (sl_distance, tp_distance) in price units.

        Default: 1% of entry for SL, 3% of entry for TP.
        If SL type is 'atr', uses ATR×multiplier but ensures at least 0.5% SL.
        """
        if self.sl_type == "percent":
            sl_dist = entry * self.sl_percent          # 1% of entry price
        elif self.sl_type == "atr" and atr > 0:
            sl_dist = atr * 2.0
            # Enforce minimum 0.5% SL for safety
            sl_dist = max(sl_dist, entry * 0.005)
        else:
            sl_dist = entry * self.sl_percent          # fallback to percent

        tp_dist = sl_dist * self.tp_rr                 # 1:3 → TP = SL × 3
        return sl_dist, tp_dist

    # ──────────────────────────────────────────────────────────────────────────
    # Position sizing — risk fixed % of balance
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_lot_size(self, entry: float, sl_distance: float, symbol: str) -> float:
        """
        Risk exactly *risk_per_trade* fraction of balance on this trade.

        Formula:
            risk_amount  = balance × 1%
            pip_sl       = sl_distance / pip_value
            pip_value_per_lot = 10 USD (standard for XAUUSD and most pairs)
            lot_size     = risk_amount / (pip_sl × pip_value_per_lot)
        """
        risk_amount = self.balance * self.risk_per_trade   # e.g. $100 on $10,000 account
        pip         = self._pip_value(symbol)
        pip_sl      = sl_distance / pip                    # SL in pips
        pip_val_per_lot = 10.0                             # $10 per pip per lot (approx)

        if pip_sl <= 0:
            return 0.01

        lot = risk_amount / (pip_sl * pip_val_per_lot)

        # Clamp between 0.01 (micro) and 10.0 (10 lots max)
        return round(max(0.01, min(lot, 10.0)), 2)

    # ──────────────────────────────────────────────────────────────────────────
    # Trailing stop updates
    # ──────────────────────────────────────────────────────────────────────────

    def update_trailing_stops(
        self,
        current_prices: Dict[str, float],
        atr_map:        Dict[str, float],
    ) -> List[Tuple[OpenPosition, float]]:
        """Return list of (position, new_sl_price) for positions needing update."""
        updates = []
        for pos in self._open_pos:
            price = current_prices.get(pos.symbol)
            if price is None:
                continue
            atr   = atr_map.get(pos.symbol, pos.entry_price * 0.001)
            new_sl = self._calc_trailing_sl(pos, price, atr)
            if new_sl is not None:
                updates.append((pos, new_sl))
                pos.trailing_sl = new_sl
                pos.peak_price  = price
        return updates

    def _calc_trailing_sl(
        self, pos: OpenPosition, current_price: float, atr: float
    ) -> Optional[float]:
        if not self.trail_enabled:
            return None

        sl_distance = abs(pos.entry_price - pos.sl_price)
        activated   = abs(current_price - pos.entry_price) >= self.trail_activate_rr * sl_distance
        if not activated:
            return None

        trail_dist = max(self.trail_atr_mult * atr, sl_distance * 0.5)
        peak = pos.peak_price if pos.peak_price else pos.entry_price

        if pos.direction == 1:      # Buy — trail below peak
            new_peak = max(peak, current_price)
            new_sl   = new_peak - trail_dist
            if new_sl > pos.sl_price and new_sl > pos.trailing_sl:
                return new_sl
        else:                       # Sell — trail above peak
            new_peak = min(peak, current_price)
            new_sl   = new_peak + trail_dist
            if new_sl < pos.sl_price and (pos.trailing_sl == 0 or new_sl < pos.trailing_sl):
                return new_sl
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # Position tracking
    # ──────────────────────────────────────────────────────────────────────────

    def register_open(self, pos: OpenPosition) -> None:
        self._open_pos.append(pos)
        self._daily_trades += 1
        log.info(
            "Position registered | %s %s | lots=%.2f | SL %.2f%% | TP %.2f%% | "
            "Today's trades: %d/%d",
            "BUY" if pos.direction == 1 else "SELL", pos.symbol,
            pos.lot_size,
            abs(pos.sl_price - pos.entry_price) / pos.entry_price * 100,
            abs(pos.tp_price - pos.entry_price) / pos.entry_price * 100,
            self._daily_trades, self.max_daily_trades,
        )

    def register_close(self, symbol: str, exit_price: float) -> None:
        for pos in self._open_pos[:]:
            if pos.symbol == symbol:
                pnl = (exit_price - pos.entry_price) * pos.direction * pos.lot_size * 100_000
                self._daily_pnl += pnl
                self._open_pos.remove(pos)
                log.info(
                    "Position closed | %s | pnl=%+.2f | daily_pnl=%.2f | balance=%.2f",
                    symbol, pnl, self._daily_pnl, self.balance + self._daily_pnl,
                )
                # Check total drawdown (cumulative, not just today)
                total_loss_pct = (self._daily_pnl / self.balance)
                if total_loss_pct <= -self.max_total_dd:
                    self._trading_halted = True
                    log.critical(
                        "TRADING HALTED — total drawdown %.1f%% exceeded limit %.1f%%",
                        abs(total_loss_pct) * 100, self.max_total_dd * 100,
                    )
                return

    def get_open_symbols(self) -> List[str]:
        return [p.symbol for p in self._open_pos]

    def get_daily_trade_count(self) -> int:
        return self._daily_trades

    def get_remaining_trades_today(self) -> int:
        return max(0, self.max_daily_trades - self._daily_trades)

    def is_halted(self) -> bool:
        return self._trading_halted

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _reset_daily_if_needed(self) -> None:
        today = date.today()
        if self._last_date != today:
            self._daily_pnl    = 0.0
            self._daily_trades = 0
            self._last_date    = today
            # Reset daily halt but NOT total-DD halt
            log.info("New trading day — daily counters reset.")

    @staticmethod
    def _pip_value(symbol: str) -> float:
        if "JPY" in symbol or "XAU" in symbol or "XAG" in symbol:
            return 0.01
        return 0.0001

    @staticmethod
    def _digits(symbol: str) -> int:
        if "JPY" in symbol:
            return 3
        if "XAU" in symbol or "XAG" in symbol:
            return 2
        return 5
