"""
OrderManager
============
High-level trade lifecycle management:
  - Receive TradeSignal + TradeDecision
  - Place order via MT5Connector
  - Track live positions
  - Monitor trailing stops and close on target/stop
  - Log all trade events
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config.settings import Config
from .mt5_connector import MT5Connector, OrderResult
from .signal_generator import TradeSignal
from ..risk.risk_manager import RiskManager, TradeDecision, OpenPosition

log = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    trade_id:    int
    symbol:      str
    direction:   int
    entry_price: float
    exit_price:  float   = 0.0
    lot_size:    float   = 0.0
    sl:          float   = 0.0
    tp:          float   = 0.0
    open_time:   Any     = None
    close_time:  Any     = None
    pnl:         float   = 0.0
    status:      str     = "open"  # open | closed_tp | closed_sl | closed_manual
    confidence:  float   = 0.0
    features:    Dict    = field(default_factory=dict)


class OrderManager:
    """
    Manages the full trade lifecycle.

    Parameters
    ----------
    cfg          : Config
    connector    : MT5Connector
    risk_manager : RiskManager
    log_dir      : directory for trade CSV logs
    """

    def __init__(
        self,
        cfg:          Config,
        connector:    MT5Connector,
        risk_manager: RiskManager,
        log_dir:      Path = Path("logs"),
    ) -> None:
        self.cfg          = cfg
        self.connector    = connector
        self.risk         = risk_manager
        self.log_dir      = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._open_trades: Dict[int, TradeRecord] = {}
        self._trade_history: List[TradeRecord]    = []
        self._next_id = 1

    # ──────────────────────────────────────────────────────────────────────────
    # Open a trade
    # ──────────────────────────────────────────────────────────────────────────

    def execute_signal(
        self,
        signal:   TradeSignal,
        decision: TradeDecision,
    ) -> Optional[TradeRecord]:
        """
        Place an order based on a validated TradeSignal + TradeDecision.
        Returns TradeRecord on success, None on failure.
        """
        if not decision.allowed:
            log.info("Trade blocked for %s: %s", signal.symbol, decision.reason)
            return None

        if signal.direction == 0:
            return None

        # Send order
        if signal.direction == 1:
            result: OrderResult = self.connector.buy(
                signal.symbol, decision.lot_size,
                sl=decision.sl_price, tp=decision.tp_price,
            )
        else:
            result = self.connector.sell(
                signal.symbol, decision.lot_size,
                sl=decision.sl_price, tp=decision.tp_price,
            )

        if not result.success:
            log.error("Order failed for %s: %s", signal.symbol, result.comment)
            return None

        # Record trade
        trade = TradeRecord(
            trade_id   = self._next_id,
            symbol     = signal.symbol,
            direction  = signal.direction,
            entry_price= signal.entry_price,
            lot_size   = decision.lot_size,
            sl         = decision.sl_price,
            tp         = decision.tp_price,
            open_time  = datetime.now(timezone.utc),
            confidence = signal.confidence,
            features   = signal.features,
            status     = "open",
        )
        self._open_trades[result.order_id] = trade
        self._next_id += 1

        # Register with risk manager
        open_pos = OpenPosition(
            symbol      = signal.symbol,
            direction   = signal.direction,
            entry_price = signal.entry_price,
            lot_size    = decision.lot_size,
            sl_price    = decision.sl_price,
            tp_price    = decision.tp_price,
            open_time   = trade.open_time,
            peak_price  = signal.entry_price,
        )
        self.risk.register_open(open_pos)

        log.info(
            "Trade opened #%d | %s %s | lots=%.2f sl=%.5f tp=%.5f conf=%.3f",
            trade.trade_id,
            "BUY" if signal.direction == 1 else "SELL",
            signal.symbol,
            decision.lot_size, decision.sl_price, decision.tp_price,
            signal.confidence,
        )
        return trade

    # ──────────────────────────────────────────────────────────────────────────
    # Monitor open trades
    # ──────────────────────────────────────────────────────────────────────────

    def monitor(self, current_prices: Dict[str, float], atr_map: Dict[str, float]) -> None:
        """
        Called on each tick/bar. Updates trailing stops and checks for
        positions that have been closed by the broker.
        """
        # Sync with broker
        live_positions = {p.ticket: p for p in self.connector.get_open_positions()}
        self._sync_closed_trades(live_positions)

        # Update trailing stops
        updates = self.risk.update_trailing_stops(current_prices, atr_map)
        for pos, new_sl in updates:
            # Find the ticket for this position
            for ticket, trade in self._open_trades.items():
                if trade.symbol == pos.symbol and trade.status == "open":
                    result = self.connector.modify_sl_tp(ticket, new_sl, trade.tp)
                    if result.success:
                        trade.sl = new_sl
                        log.info("Trailing stop updated for %s: new_sl=%.5f", pos.symbol, new_sl)
                    break

    def _sync_closed_trades(self, live_positions: Dict[int, Any]) -> None:
        """Detect positions closed by broker (hit SL/TP) and update records."""
        for ticket in list(self._open_trades.keys()):
            if ticket not in live_positions and ticket != 0:  # 0 = paper trade
                trade = self._open_trades[ticket]
                if trade.status == "open":
                    trade.status     = "closed_broker"
                    trade.close_time = datetime.now(timezone.utc)
                    self._close_trade(ticket, trade)

    def _close_trade(self, ticket: int, trade: TradeRecord) -> None:
        self._trade_history.append(trade)
        del self._open_trades[ticket]
        self.risk.register_close(trade.symbol, trade.exit_price)
        self._write_trade_log(trade)
        log.info(
            "Trade closed #%d | %s | pnl=%.2f | status=%s",
            trade.trade_id, trade.symbol, trade.pnl, trade.status,
        )

    def close_all(self) -> None:
        """Emergency close all open positions."""
        for ticket, trade in list(self._open_trades.items()):
            result = self.connector.close_position(ticket)
            if result.success:
                trade.status     = "closed_manual"
                trade.close_time = datetime.now(timezone.utc)
                self._close_trade(ticket, trade)

    # ──────────────────────────────────────────────────────────────────────────
    # Logging
    # ──────────────────────────────────────────────────────────────────────────

    def _write_trade_log(self, trade: TradeRecord) -> None:
        path = self.log_dir / "trades.csv"
        row = {
            "trade_id":   trade.trade_id,
            "symbol":     trade.symbol,
            "direction":  trade.direction,
            "entry":      trade.entry_price,
            "exit":       trade.exit_price,
            "lot_size":   trade.lot_size,
            "sl":         trade.sl,
            "tp":         trade.tp,
            "open_time":  trade.open_time,
            "close_time": trade.close_time,
            "pnl":        trade.pnl,
            "status":     trade.status,
            "confidence": trade.confidence,
        }
        df  = pd.DataFrame([row])
        hdr = not path.exists()
        df.to_csv(path, mode="a", header=hdr, index=False)

    def get_summary(self) -> Dict[str, Any]:
        """Return performance summary of closed trades."""
        if not self._trade_history:
            return {"trades": 0}
        pnls = [t.pnl for t in self._trade_history]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        return {
            "trades":       len(pnls),
            "win_rate":     round(len(wins) / max(len(pnls), 1), 4),
            "avg_win":      round(sum(wins) / max(len(wins), 1), 2),
            "avg_loss":     round(sum(losses) / max(len(losses), 1), 2),
            "total_pnl":    round(sum(pnls), 2),
            "profit_factor": round(abs(sum(wins)) / max(abs(sum(losses)), 1e-9), 2),
            "max_dd":       round(min(pnls, default=0), 2),
        }
