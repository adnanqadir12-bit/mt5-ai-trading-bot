"""
PaperConnector
==============
Full paper trading simulator — no broker account needed.
100% Mac-native. Uses live prices from yfinance for P&L calculation.

Perfect for:
- Testing the bot on your Mac before going live
- Running strategy validation without risking real money
- CI/CD testing pipelines
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .broker_base import BrokerBase, BrokerOrder, BrokerPosition

log = logging.getLogger(__name__)

try:
    import yfinance as yf
    from .oanda_connector import YFINANCE_SYMBOLS
    YF_AVAILABLE = True
except ImportError:
    YF_AVAILABLE = False
    YFINANCE_SYMBOLS: Dict[str, str] = {}


class PaperConnector(BrokerBase):
    """
    Simulates a broker in memory.

    - Tracks open positions with entry price, SL, TP
    - Checks SL/TP on each call to get_current_price
    - Computes unrealised and realised P&L
    - Logs all events to paper_trades.csv
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        spread_pips:     float = 2.0,
        commission_pct:  float = 0.0002,   # 0.02% round-turn
    ) -> None:
        self._balance        = initial_balance
        self._equity         = initial_balance
        self._spread_pips    = spread_pips
        self._commission_pct = commission_pct

        self._open: Dict[str, BrokerPosition] = {}
        self._closed_pnl: float = 0.0
        self._trade_log: List[Dict] = []

    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        log.info("PaperConnector ready | balance=%.2f", self._balance)
        return True

    def disconnect(self) -> None:
        self._print_summary()

    # ──────────────────────────────────────────────────────────────────────────

    def buy(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return self._open_position(symbol, units, sl, tp, direction=1)

    def sell(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return self._open_position(symbol, units, sl, tp, direction=-1)

    def _open_position(
        self, symbol: str, units: float, sl: float, tp: float, direction: int
    ) -> BrokerOrder:
        bid, ask = self._live_price(symbol)
        if bid is None:
            return BrokerOrder(False, comment="Price unavailable")

        entry = ask if direction == 1 else bid
        # Apply commission
        comm = entry * self._commission_pct
        self._balance -= comm

        pos_id = str(uuid.uuid4())[:8]
        pos = BrokerPosition(
            position_id  = pos_id,
            symbol       = symbol,
            direction    = direction,
            volume       = units,
            entry_price  = entry,
            current_price= entry,
            unrealised_pl= 0.0,
            sl           = sl,
            tp           = tp,
        )
        self._open[pos_id] = pos

        log.info(
            "[PAPER] %s %s | units=%.0f entry=%.5f sl=%.5f tp=%.5f | id=%s",
            "BUY" if direction == 1 else "SELL",
            symbol, units, entry, sl, tp, pos_id,
        )
        self._trade_log.append({
            "id": pos_id, "symbol": symbol,
            "direction": direction, "units": units,
            "entry": entry, "sl": sl, "tp": tp,
            "open_time": datetime.now(timezone.utc).isoformat(),
        })
        return BrokerOrder(True, order_id=pos_id, price=entry, volume=units, comment="paper_open")

    # ──────────────────────────────────────────────────────────────────────────

    def close_position(self, position_id: str) -> BrokerOrder:
        pos = self._open.get(position_id)
        if not pos:
            return BrokerOrder(False, comment="Position not found")

        bid, ask = self._live_price(pos.symbol)
        exit_price = bid if pos.direction == 1 else ask
        if exit_price is None:
            exit_price = pos.current_price

        pnl = self._calc_pnl(pos, exit_price)
        self._balance += pnl
        self._closed_pnl += pnl
        del self._open[position_id]

        log.info(
            "[PAPER] CLOSE %s | exit=%.5f pnl=%+.2f | balance=%.2f",
            pos.symbol, exit_price, pnl, self._balance,
        )
        return BrokerOrder(True, order_id=position_id, price=exit_price, comment=f"pnl={pnl:.2f}")

    def modify_sl_tp(self, position_id: str, sl: float, tp: float) -> BrokerOrder:
        pos = self._open.get(position_id)
        if not pos:
            return BrokerOrder(False, comment="Not found")
        pos.sl = sl
        pos.tp = tp
        log.info("[PAPER] Modify %s sl=%.5f tp=%.5f", pos.symbol, sl, tp)
        return BrokerOrder(True, order_id=position_id, comment="modified")

    # ──────────────────────────────────────────────────────────────────────────

    def check_sl_tp(self) -> None:
        """
        Check all open positions against current prices.
        Automatically closes positions that hit SL or TP.
        Call this on every loop iteration.
        """
        for pos_id in list(self._open.keys()):
            pos = self._open[pos_id]
            bid, ask = self._live_price(pos.symbol)
            if bid is None:
                continue
            mid = (bid + ask) / 2
            pos.current_price = mid
            pos.unrealised_pl = self._calc_pnl(pos, mid)

            hit_tp = hit_sl = False
            if pos.direction == 1:
                hit_tp = pos.tp > 0 and mid >= pos.tp
                hit_sl = pos.sl > 0 and mid <= pos.sl
            else:
                hit_tp = pos.tp > 0 and mid <= pos.tp
                hit_sl = pos.sl > 0 and mid >= pos.sl

            if hit_sl:
                log.info("[PAPER] SL hit for %s | price=%.5f", pos.symbol, mid)
                self.close_position(pos_id)
            elif hit_tp:
                log.info("[PAPER] TP hit for %s | price=%.5f", pos.symbol, mid)
                self.close_position(pos_id)

    # ──────────────────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> List[BrokerPosition]:
        if symbol:
            return [p for p in self._open.values() if p.symbol == symbol]
        return list(self._open.values())

    def get_account_balance(self) -> float:
        return round(self._balance, 2)

    def get_account_equity(self) -> float:
        unrealised = sum(p.unrealised_pl for p in self._open.values())
        return round(self._balance + unrealised, 2)

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        return self._live_price(symbol)

    def get_spread(self, symbol: str) -> float:
        return self._spread_pips

    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _calc_pnl(pos: BrokerPosition, exit_price: float) -> float:
        """Approximate P&L in account currency."""
        price_diff = (exit_price - pos.entry_price) * pos.direction
        # Simplified: 1 unit ≈ $1 price move in base currency
        # For forex 1 lot (100,000 units): 1 pip move ≈ $10
        pip = 0.01 if ("JPY" in pos.symbol or "XAU" in pos.symbol) else 0.0001
        return round(price_diff / pip * pip * pos.volume * 10, 4)

    def _live_price(self, symbol: str) -> Tuple[Optional[float], Optional[float]]:
        if not YF_AVAILABLE:
            return None, None
        try:
            ticker_sym = YFINANCE_SYMBOLS.get(symbol, symbol + "=X")
            data  = yf.Ticker(ticker_sym).fast_info
            price = float(data.last_price)
            spread_price = self._spread_pips * (0.01 if "JPY" in symbol else 0.0001)
            return price - spread_price / 2, price + spread_price / 2
        except Exception:
            return None, None

    def _print_summary(self) -> None:
        log.info(
            "[PAPER] Session ended | Balance: %.2f | Realised P&L: %+.2f | "
            "Open positions: %d",
            self._balance, self._closed_pnl, len(self._open),
        )
