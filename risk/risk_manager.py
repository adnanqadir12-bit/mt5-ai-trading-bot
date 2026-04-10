"""
RiskManager
===========
Centralised risk control layer.  Called before every order to decide:
  • Whether to trade at all (daily DD / max positions / spread checks)
  • Position size (Kelly / volatility-target / fixed %)
  • Stop-loss and take-profit price levels
  • Trailing stop activation and adjustment
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class TradeDecision:
    allowed:     bool
    reason:      str        = ""
    lot_size:    float      = 0.0
    sl_price:    float      = 0.0
    tp_price:    float      = 0.0
    sl_pips:     float      = 0.0
    tp_pips:     float      = 0.0
    rr_ratio:    float      = 0.0


@dataclass
class OpenPosition:
    symbol:       str
    direction:    int        # 1=buy, -1=sell
    entry_price:  float
    lot_size:     float
    sl_price:     float
    tp_price:     float
    open_time:    Any        = None
    trailing_sl:  float      = 0.0
    peak_price:   float      = 0.0


class RiskManager:
    """
    Stateful risk manager — tracks open positions and daily P&L.

    Parameters
    ----------
    cfg     : Config
    balance : float  — starting / current account balance
    """

    def __init__(self, cfg: Any, balance: float = 10_000.0) -> None:
        self.cfg         = cfg
        self.balance     = balance
        self._open_pos:  List[OpenPosition] = []
        self._daily_pnl: float = 0.0
        self._last_date: Optional[date] = None
        self._trading_halted: bool = False

        r = cfg.risk
        self.max_risk_per_trade: float = float(r.get("max_risk_per_trade", 0.01))
        self.max_open_pos:       int   = int(r.get("max_open_positions", 5))
        self.max_daily_dd:       float = float(r.get("max_daily_drawdown", 0.05))
        self.max_total_dd:       float = float(r.get("max_total_drawdown", 0.15))
        self.sizing_method:      str   = str(r.get("position_sizing", "kelly"))
        self.kelly_fraction:     float = float(r.get("kelly_fraction", 0.25))
        self.vol_target:         float = float(r.get("volatility_target", 0.10))
        self.min_rr:             float = float(r.get("min_rr_ratio", 1.5))
        self.max_spread:         float = float(cfg.signals.filters.get("max_spread_pips", 5.0))
        self.corr_threshold:     float = float(r.get("correlation_threshold", 0.70))

        sl_cfg = r.sl if hasattr(r, "sl") else r.get("stop_loss", {})
        self.sl_type:            str   = str(sl_cfg.get("type", "atr") if hasattr(sl_cfg, "get") else "atr")
        self.atr_sl_mult:        float = float(sl_cfg.get("atr_multiplier", 2.0) if hasattr(sl_cfg, "get") else 2.0)
        self.fixed_sl_pips:      float = float(sl_cfg.get("fixed_pips", 30) if hasattr(sl_cfg, "get") else 30)

        tp_cfg = r.get("take_profit", {}) if hasattr(r, "get") else {}
        self.tp_type:            str   = str(tp_cfg.get("type", "rr") if hasattr(tp_cfg, "get") else "rr")
        self.tp_rr:              float = float(tp_cfg.get("rr_ratio", 2.0) if hasattr(tp_cfg, "get") else 2.0)

        ts_cfg = r.get("trailing_stop", {}) if hasattr(r, "get") else {}
        self.trail_enabled:      bool  = bool(ts_cfg.get("enabled", True) if hasattr(ts_cfg, "get") else True)
        self.trail_activate_rr:  float = float(ts_cfg.get("activation_rr", 1.0) if hasattr(ts_cfg, "get") else 1.0)
        self.trail_atr_mult:     float = float(ts_cfg.get("trail_atr_multiplier", 1.5) if hasattr(ts_cfg, "get") else 1.5)

    # ──────────────────────────────────────────────────────────────────────────
    # Pre-trade checks
    # ──────────────────────────────────────────────────────────────────────────

    def evaluate_trade(
        self,
        symbol:    str,
        direction: int,          # 1=buy, -1=sell
        entry:     float,
        atr:       float,
        spread:    float,
        confidence: float = 0.5,
        win_rate:   float = 0.5,  # historical win rate for Kelly
        avg_win:    float = 0.0,
        avg_loss:   float = 0.0,
    ) -> TradeDecision:
        """Return a TradeDecision with all parameters computed."""
        # ── Hard blocks ──
        if self._trading_halted:
            return TradeDecision(False, "Trading halted — max drawdown breached")
        if len(self._open_pos) >= self.max_open_pos:
            return TradeDecision(False, f"Max open positions ({self.max_open_pos}) reached")
        if spread > self.max_spread:
            return TradeDecision(False, f"Spread {spread:.1f} > max {self.max_spread}")
        self._reset_daily_if_needed()
        if self._daily_pnl <= -self.max_daily_dd * self.balance:
            return TradeDecision(False, "Daily drawdown limit reached")

        # ── Compute SL / TP ──
        sl_pips = self._compute_sl_pips(atr, symbol)
        tp_pips = self._compute_tp_pips(sl_pips)
        rr      = tp_pips / max(sl_pips, 1e-9)

        if rr < self.min_rr:
            return TradeDecision(False, f"R:R {rr:.2f} < minimum {self.min_rr}")

        # Price levels
        pip_val = self._pip_value(symbol)
        if direction == 1:   # Buy
            sl_price = entry - sl_pips * pip_val
            tp_price = entry + tp_pips * pip_val
        else:                # Sell
            sl_price = entry + sl_pips * pip_val
            tp_price = entry - tp_pips * pip_val

        # ── Position size ──
        lot_size = self._compute_lot_size(
            symbol, entry, sl_pips, pip_val,
            win_rate, avg_win, avg_loss, atr,
        )

        return TradeDecision(
            allowed=True,
            lot_size=lot_size,
            sl_price=round(sl_price, self._digits(symbol)),
            tp_price=round(tp_price, self._digits(symbol)),
            sl_pips=sl_pips,
            tp_pips=tp_pips,
            rr_ratio=round(rr, 2),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Trailing stop management
    # ──────────────────────────────────────────────────────────────────────────

    def update_trailing_stops(
        self, current_prices: Dict[str, float], atr_map: Dict[str, float]
    ) -> List[Tuple[OpenPosition, float]]:
        """
        Check each open position for trailing stop update.
        Returns list of (position, new_sl_price) for positions that need update.
        """
        updates = []
        for pos in self._open_pos:
            price = current_prices.get(pos.symbol)
            if price is None:
                continue
            atr = atr_map.get(pos.symbol, 0.001)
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

        pip_val   = self._pip_value(pos.symbol)
        sl_dist   = abs(pos.entry_price - pos.sl_price)
        activated = (
            abs(current_price - pos.entry_price) >= self.trail_activate_rr * sl_dist
        )
        if not activated:
            return None

        trail_dist = self.trail_atr_mult * atr
        peak       = pos.peak_price if pos.peak_price else pos.entry_price

        if pos.direction == 1:   # Buy
            new_peak = max(peak, current_price)
            new_sl   = new_peak - trail_dist
            if new_sl > pos.sl_price and new_sl > pos.trailing_sl:
                return new_sl
        else:                    # Sell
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
        log.info(
            "Position registered: %s %s | lots=%.2f sl=%.5f tp=%.5f",
            "BUY" if pos.direction == 1 else "SELL",
            pos.symbol, pos.lot_size, pos.sl_price, pos.tp_price,
        )

    def register_close(self, symbol: str, exit_price: float) -> None:
        for pos in self._open_pos[:]:
            if pos.symbol == symbol:
                pnl = (exit_price - pos.entry_price) * pos.direction * pos.lot_size * 100_000
                self._daily_pnl += pnl
                self._open_pos.remove(pos)
                log.info("Position closed: %s | pnl=%.2f | daily_pnl=%.2f", symbol, pnl, self._daily_pnl)
                # Check total drawdown
                if self._daily_pnl <= -self.max_total_dd * self.balance:
                    self._trading_halted = True
                    log.warning("TRADING HALTED — max total drawdown breached")
                return

    def get_open_symbols(self) -> List[str]:
        return [p.symbol for p in self._open_pos]

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_sl_pips(self, atr: float, symbol: str) -> float:
        if self.sl_type == "atr":
            pip_val = self._pip_value(symbol)
            return max(self.atr_sl_mult * atr / pip_val, 10.0)
        return float(self.fixed_sl_pips)

    def _compute_tp_pips(self, sl_pips: float) -> float:
        if self.tp_type == "rr":
            return sl_pips * self.tp_rr
        return sl_pips * 2.0

    def _compute_lot_size(
        self,
        symbol:   str,
        entry:    float,
        sl_pips:  float,
        pip_val:  float,
        win_rate: float,
        avg_win:  float,
        avg_loss: float,
        atr:      float,
    ) -> float:
        if self.sizing_method == "kelly":
            lot = self._kelly_lot(win_rate, avg_win, avg_loss, sl_pips, pip_val)
        elif self.sizing_method == "volatility_target":
            lot = self._vol_target_lot(entry, atr)
        else:
            lot = self._fixed_risk_lot(sl_pips, pip_val)

        return round(max(0.01, min(lot, 10.0)), 2)  # clip to [0.01, 10.0]

    def _fixed_risk_lot(self, sl_pips: float, pip_val_per_lot: float) -> float:
        """Risk a fixed % of balance per trade."""
        risk_amount = self.balance * self.max_risk_per_trade
        pip_value_usd = pip_val_per_lot * 100_000  # 1 lot
        return risk_amount / max(sl_pips * pip_value_usd, 1e-9)

    def _kelly_lot(
        self, win_rate: float, avg_win: float, avg_loss: float,
        sl_pips: float, pip_val: float,
    ) -> float:
        """Fractional Kelly criterion."""
        if avg_loss <= 0 or avg_win <= 0:
            return self._fixed_risk_lot(sl_pips, pip_val)
        odds  = avg_win / avg_loss
        kelly = (win_rate * (odds + 1) - 1) / odds
        kelly = max(0.0, kelly) * self.kelly_fraction
        risk_amount = self.balance * kelly
        pip_value_usd = pip_val * 100_000
        return risk_amount / max(sl_pips * pip_value_usd, 1e-9)

    def _vol_target_lot(self, entry: float, atr: float) -> float:
        """Size so that daily volatility exposure equals vol_target * balance."""
        if atr <= 0:
            return 0.01
        daily_vol_per_lot = atr * np.sqrt(252) * 100_000
        target_vol_usd    = self.vol_target * self.balance
        return target_vol_usd / max(daily_vol_per_lot, 1e-9)

    @staticmethod
    def _pip_value(symbol: str) -> float:
        """Return pip value in price units (0.0001 for most forex, 0.01 for JPY pairs/XAUUSD)."""
        if "JPY" in symbol or symbol in ("XAUUSD", "XAGUSD"):
            return 0.01
        return 0.0001

    @staticmethod
    def _digits(symbol: str) -> int:
        if "JPY" in symbol:
            return 3
        if symbol in ("XAUUSD", "XAGUSD"):
            return 2
        return 5

    def _reset_daily_if_needed(self) -> None:
        today = date.today()
        if self._last_date != today:
            self._daily_pnl = 0.0
            self._last_date = today
            self._trading_halted = False  # Reset daily halt (not total DD halt)
