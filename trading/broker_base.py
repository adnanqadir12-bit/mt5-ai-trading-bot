"""
BrokerBase
==========
Abstract interface that every broker connector must implement.
Allows swapping OANDA ↔ Paper ↔ future brokers without touching
the rest of the bot.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class BrokerOrder:
    success:    bool
    order_id:   str   = ""
    retcode:    int   = 0
    comment:    str   = ""
    price:      float = 0.0
    volume:     float = 0.0


@dataclass
class BrokerPosition:
    position_id:  str
    symbol:       str
    direction:    int        # 1=buy, -1=sell
    volume:       float
    entry_price:  float
    current_price:float
    unrealised_pl:float
    sl:           float
    tp:           float


class BrokerBase(ABC):
    """Every broker connector must implement these methods."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection / authenticate. Returns True on success."""

    @abstractmethod
    def disconnect(self) -> None:
        """Clean up connection."""

    @abstractmethod
    def buy(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        """Open a long position. *units* is in base currency (e.g. 1000 = 0.01 lot)."""

    @abstractmethod
    def sell(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        """Open a short position."""

    @abstractmethod
    def close_position(self, position_id: str) -> BrokerOrder:
        """Close a specific open position."""

    @abstractmethod
    def modify_sl_tp(
        self, position_id: str, sl: float, tp: float
    ) -> BrokerOrder:
        """Modify stop-loss and take-profit of an open position."""

    @abstractmethod
    def get_open_positions(self, symbol: Optional[str] = None) -> List[BrokerPosition]:
        """Return list of currently open positions."""

    @abstractmethod
    def get_account_balance(self) -> float:
        """Return account cash balance."""

    @abstractmethod
    def get_account_equity(self) -> float:
        """Return account equity (balance + unrealised P&L)."""

    @abstractmethod
    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        """Return (bid, ask) for symbol."""

    @abstractmethod
    def get_spread(self, symbol: str) -> float:
        """Return current spread in pips."""
