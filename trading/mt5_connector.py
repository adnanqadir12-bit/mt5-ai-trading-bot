"""
MT5Connector
============
Low-level interface to MetaTrader 5 for order placement and management.
Wraps all mt5.* calls so the rest of the bot only sees clean Python objects.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    mt5 = None  # type: ignore

from ..config.settings import Config

log = logging.getLogger(__name__)


@dataclass
class OrderResult:
    success:    bool
    order_id:   int   = 0
    retcode:    int   = 0
    comment:    str   = ""
    price:      float = 0.0
    volume:     float = 0.0


@dataclass
class PositionInfo:
    ticket:     int
    symbol:     str
    type:       int          # 0=buy, 1=sell
    volume:     float
    price_open: float
    price_current: float
    sl:         float
    tp:         float
    profit:     float
    magic:      int
    comment:    str


class MT5Connector:
    """Thread-safe wrapper around the MetaTrader 5 Python API."""

    def __init__(self, cfg: Config) -> None:
        self.cfg     = cfg
        self._magic  = int(cfg.trading.get("magic_number", 20260410))
        self._comment= str(cfg.trading.get("order_comment", "MT5_AI_Bot"))
        self._retries= int(cfg.trading.get("max_retries", 3))
        self._delay  = float(cfg.trading.get("retry_delay_seconds", 2))
        self._mode   = str(cfg.trading.get("mode", "paper"))
        self._connected = False

    # ──────────────────────────────────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            log.warning("MT5 not available — running in PAPER mode.")
            self._connected = False
            return False
        # Re-use existing connection if already open
        if mt5.terminal_info() is not None:
            self._connected = True
            return True
        kwargs: Dict = {}
        if self.cfg.mt5.get("login"):
            kwargs["login"] = int(self.cfg.mt5.login)
        if self.cfg.mt5.get("password"):
            kwargs["password"] = self.cfg.mt5.password
        if self.cfg.mt5.get("server"):
            kwargs["server"] = self.cfg.mt5.server
        if self.cfg.mt5.get("path"):
            kwargs["path"] = self.cfg.mt5.path
        kwargs["timeout"] = int(self.cfg.mt5.get("timeout", 60000))

        if mt5.initialize(**kwargs):
            self._connected = True
            log.info("MT5Connector connected.")
            return True
        log.error("MT5 connection failed: %s", mt5.last_error())
        return False

    def disconnect(self) -> None:
        if MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False

    # ──────────────────────────────────────────────────────────────────────────
    # Market Orders
    # ──────────────────────────────────────────────────────────────────────────

    def buy(
        self, symbol: str, volume: float,
        sl: float = 0.0, tp: float = 0.0,
        deviation: int = 20,
    ) -> OrderResult:
        return self._send_order(symbol, mt5.ORDER_TYPE_BUY if MT5_AVAILABLE else 0,
                                volume, sl, tp, deviation)

    def sell(
        self, symbol: str, volume: float,
        sl: float = 0.0, tp: float = 0.0,
        deviation: int = 20,
    ) -> OrderResult:
        return self._send_order(symbol, mt5.ORDER_TYPE_SELL if MT5_AVAILABLE else 1,
                                volume, sl, tp, deviation)

    def close_position(self, ticket: int) -> OrderResult:
        """Close a specific position by ticket number."""
        if self._mode == "paper" or not self._connected:
            log.info("[PAPER] Close position ticket=%d", ticket)
            return OrderResult(True, ticket, 0, "paper close")

        pos = self._get_position_by_ticket(ticket)
        if pos is None:
            return OrderResult(False, 0, -1, "Position not found")

        close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(pos.symbol)
        price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

        request = {
            "action":   mt5.TRADE_ACTION_DEAL,
            "symbol":   pos.symbol,
            "volume":   pos.volume,
            "type":     close_type,
            "position": ticket,
            "price":    price,
            "deviation":20,
            "magic":    self._magic,
            "comment":  f"{self._comment}_close",
            "type_time":mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(pos.symbol),
        }
        return self._execute(request)

    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> OrderResult:
        """Modify stop-loss and take-profit of an open position."""
        if self._mode == "paper" or not self._connected:
            log.info("[PAPER] Modify ticket=%d sl=%.5f tp=%.5f", ticket, sl, tp)
            return OrderResult(True, ticket, 0, "paper modify")

        request = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl":       sl,
            "tp":       tp,
        }
        return self._execute(request)

    # ──────────────────────────────────────────────────────────────────────────
    # Positions / Account
    # ──────────────────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> List[PositionInfo]:
        if not self._connected or not MT5_AVAILABLE:
            return []
        if symbol:
            raw = mt5.positions_get(symbol=symbol)
        else:
            raw = mt5.positions_get()
        if raw is None:
            return []
        return [
            PositionInfo(
                ticket=p.ticket, symbol=p.symbol, type=p.type,
                volume=p.volume, price_open=p.price_open,
                price_current=p.price_current, sl=p.sl, tp=p.tp,
                profit=p.profit, magic=p.magic, comment=p.comment,
            )
            for p in raw
            if p.magic == self._magic
        ]

    def get_account_balance(self) -> float:
        if not self._connected or not MT5_AVAILABLE:
            return 0.0
        info = mt5.account_info()
        return info.balance if info else 0.0

    def get_account_equity(self) -> float:
        if not self._connected or not MT5_AVAILABLE:
            return 0.0
        info = mt5.account_info()
        return info.equity if info else 0.0

    def get_spread(self, symbol: str) -> float:
        """Return current spread in pips."""
        if not self._connected or not MT5_AVAILABLE:
            return 2.0
        info = mt5.symbol_info(symbol)
        if info is None:
            return 2.0
        return info.spread * info.point / self._pip_value(symbol)

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _send_order(
        self,
        symbol: str,
        order_type: int,
        volume: float,
        sl: float,
        tp: float,
        deviation: int,
    ) -> OrderResult:
        if self._mode == "paper" or not self._connected:
            log.info(
                "[PAPER] %s %s vol=%.2f sl=%.5f tp=%.5f",
                "BUY" if order_type == 0 else "SELL", symbol, volume, sl, tp,
            )
            return OrderResult(True, 0, 0, "paper trade", volume=volume)

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return OrderResult(False, 0, -1, f"No tick for {symbol}")
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid

        request: Dict = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       float(volume),
            "type":         order_type,
            "price":        price,
            "deviation":    deviation,
            "magic":        self._magic,
            "comment":      self._comment,
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(symbol),
        }
        if sl > 0:
            request["sl"] = sl
        if tp > 0:
            request["tp"] = tp

        return self._execute(request)

    def _execute(self, request: Dict) -> OrderResult:
        for attempt in range(self._retries):
            result = mt5.order_send(request)
            if result is None:
                log.warning("order_send returned None (attempt %d)", attempt + 1)
                time.sleep(self._delay)
                continue
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                log.info("Order executed: ticket=%d price=%.5f", result.order, result.price)
                return OrderResult(
                    True, result.order, result.retcode,
                    result.comment, result.price, result.volume,
                )
            elif result.retcode in (
                mt5.TRADE_RETCODE_REQUOTE,
                mt5.TRADE_RETCODE_PRICE_CHANGED,
            ):
                log.warning("Requote/price change (attempt %d) — retrying", attempt + 1)
                time.sleep(self._delay)
            else:
                log.error("Order failed: retcode=%d comment=%s", result.retcode, result.comment)
                return OrderResult(False, 0, result.retcode, result.comment)
        return OrderResult(False, 0, -1, "Max retries exceeded")

    def _get_position_by_ticket(self, ticket: int) -> Optional[PositionInfo]:
        positions = self.get_open_positions()
        for p in positions:
            if p.ticket == ticket:
                return p
        return None

    def _get_filling_mode(self, symbol: str) -> int:
        if not MT5_AVAILABLE:
            return 0
        info = mt5.symbol_info(symbol)
        if info is None:
            return mt5.ORDER_FILLING_IOC
        if info.filling_mode & mt5.ORDER_FILLING_FOK:
            return mt5.ORDER_FILLING_FOK
        if info.filling_mode & mt5.ORDER_FILLING_IOC:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    @staticmethod
    def _pip_value(symbol: str) -> float:
        if "JPY" in symbol or symbol in ("XAUUSD", "XAGUSD"):
            return 0.01
        return 0.0001
