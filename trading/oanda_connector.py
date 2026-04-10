"""
OANDAConnector
==============
Live and demo trading via the OANDA v20 REST API.
Works 100% on macOS — no Windows / MT5 required.

Supported instruments
---------------------
XAU_USD (Gold), EUR_USD, GBP_USD, USD_JPY, AUD_USD,
USD_CAD, USD_CHF, NZD_USD, EUR_JPY, GBP_JPY and all
other OANDA-listed instruments.

Setup
-----
1. Open a free OANDA demo account at: https://www.oanda.com
2. Go to: My Account → Manage API Access → Generate Token
3. Add to .env:
      OANDA_API_KEY=your_token_here
      OANDA_ACCOUNT_ID=001-001-XXXXXXX-001
      OANDA_ENVIRONMENT=practice   # or "live"

OANDA units vs lots
-------------------
OANDA uses "units" (not lots):
  100,000 units = 1 standard lot
   10,000 units = 1 mini lot
    1,000 units = 1 micro lot

The connector converts lot_size → units automatically.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

from .broker_base import BrokerBase, BrokerOrder, BrokerPosition

log = logging.getLogger(__name__)

try:
    import oandapyV20
    import oandapyV20.endpoints.accounts as accounts
    import oandapyV20.endpoints.orders as orders
    import oandapyV20.endpoints.positions as positions
    import oandapyV20.endpoints.pricing as pricing
    import oandapyV20.endpoints.trades as trades
    from oandapyV20.exceptions import V20Error
    OANDA_AVAILABLE = True
except ImportError:
    OANDA_AVAILABLE = False
    log.warning("oandapyV20 not installed. Run: pip install oandapyV20")


# ─────────────────────────────────────────────────────────────────────────────
# Symbol mapping: bot name → OANDA instrument
# ─────────────────────────────────────────────────────────────────────────────
OANDA_INSTRUMENTS: Dict[str, str] = {
    "XAUUSD": "XAU_USD",
    "XAGUSD": "XAG_USD",
    "EURUSD": "EUR_USD",
    "GBPUSD": "GBP_USD",
    "USDJPY": "USD_JPY",
    "AUDUSD": "AUD_USD",
    "USDCAD": "USD_CAD",
    "USDCHF": "USD_CHF",
    "NZDUSD": "NZD_USD",
    "EURJPY": "EUR_JPY",
    "GBPJPY": "GBP_JPY",
    "EURGBP": "EUR_GBP",
}

# Pip value per instrument
PIP_SIZE: Dict[str, float] = {
    "XAU_USD": 0.01,
    "XAG_USD": 0.001,
    "USD_JPY": 0.01,
    "EUR_JPY": 0.01,
    "GBP_JPY": 0.01,
}

LOT_TO_UNITS = 100_000   # 1 lot = 100,000 units


class OANDAConnector(BrokerBase):
    """
    Full OANDA v20 REST API connector.
    Works on macOS, Linux, Windows — no MetaTrader needed.
    """

    def __init__(
        self,
        api_key:     Optional[str] = None,
        account_id:  Optional[str] = None,
        environment: str           = "practice",   # "practice" or "live"
        max_retries: int           = 3,
    ) -> None:
        self._api_key     = api_key     or os.getenv("OANDA_API_KEY", "")
        self._account_id  = account_id  or os.getenv("OANDA_ACCOUNT_ID", "")
        self._environment = environment or os.getenv("OANDA_ENVIRONMENT", "practice")
        self._max_retries = max_retries
        self._client: Optional[oandapyV20.API] = None
        self._connected = False

    # ──────────────────────────────────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        if not OANDA_AVAILABLE:
            log.error("oandapyV20 not installed. Run: pip install oandapyV20")
            return False
        if not self._api_key or not self._account_id:
            log.error(
                "OANDA credentials missing. Set OANDA_API_KEY and OANDA_ACCOUNT_ID in .env"
            )
            return False

        try:
            self._client = oandapyV20.API(
                access_token=self._api_key,
                environment=self._environment,
            )
            # Test the connection
            req = accounts.AccountSummary(self._account_id)
            resp = self._client.request(req)
            acct = resp["account"]
            log.info(
                "OANDA connected | Account: %s | Balance: %s %s | Env: %s",
                acct.get("id"), acct.get("balance"),
                acct.get("currency"), self._environment,
            )
            self._connected = True
            return True
        except Exception as exc:
            log.error("OANDA connection failed: %s", exc)
            return False

    def disconnect(self) -> None:
        self._connected = False
        self._client    = None
        log.info("OANDA disconnected.")

    # ──────────────────────────────────────────────────────────────────────────
    # Order placement
    # ──────────────────────────────────────────────────────────────────────────

    def buy(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return self._market_order(symbol, units, sl, tp, direction=1)

    def sell(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return self._market_order(symbol, units, sl, tp, direction=-1)

    def _market_order(
        self, symbol: str, units: float,
        sl: float, tp: float, direction: int,
    ) -> BrokerOrder:
        if not self._connected or self._client is None:
            return BrokerOrder(False, comment="Not connected")

        instrument = OANDA_INSTRUMENTS.get(symbol, symbol)
        signed_units = str(int(units * direction))   # positive=buy, negative=sell

        order_body: Dict = {
            "order": {
                "type":        "MARKET",
                "instrument":  instrument,
                "units":       signed_units,
                "timeInForce": "FOK",
                "positionFill":"DEFAULT",
            }
        }

        digits = self._price_digits(instrument)

        if sl > 0:
            order_body["order"]["stopLossOnFill"] = {
                "price": str(round(sl, digits)),
                "timeInForce": "GTC",
            }
        if tp > 0:
            order_body["order"]["takeProfitOnFill"] = {
                "price": str(round(tp, digits)),
                "timeInForce": "GTC",
            }

        for attempt in range(self._max_retries):
            try:
                req    = orders.OrderCreate(self._account_id, data=order_body)
                resp   = self._client.request(req)
                filled = resp.get("orderFillTransaction") or resp.get("relatedTransactionIDs")
                trade_id = ""
                fill_price = 0.0

                if resp.get("orderFillTransaction"):
                    trade_id   = resp["orderFillTransaction"].get("tradeOpened", {}).get("tradeID", "")
                    fill_price = float(resp["orderFillTransaction"].get("price", 0))

                log.info(
                    "OANDA order filled | %s %s | units=%s | price=%.5f | trade_id=%s",
                    "BUY" if direction == 1 else "SELL",
                    symbol, signed_units, fill_price, trade_id,
                )
                return BrokerOrder(
                    success=True, order_id=trade_id,
                    price=fill_price, volume=abs(units),
                    comment="filled",
                )
            except V20Error as exc:
                log.warning("OANDA order attempt %d failed: %s", attempt + 1, exc)
                time.sleep(2)

        return BrokerOrder(False, comment="Max retries exceeded")

    # ──────────────────────────────────────────────────────────────────────────
    # Position management
    # ──────────────────────────────────────────────────────────────────────────

    def close_position(self, position_id: str) -> BrokerOrder:
        if not self._connected or not self._client:
            return BrokerOrder(False, comment="Not connected")
        try:
            req  = trades.TradeClose(self._account_id, position_id)
            resp = self._client.request(req)
            txn  = resp.get("orderFillTransaction", {})
            log.info("OANDA position closed: trade_id=%s", position_id)
            return BrokerOrder(
                True, order_id=position_id,
                price=float(txn.get("price", 0)), comment="closed",
            )
        except V20Error as exc:
            log.error("Close position failed: %s", exc)
            return BrokerOrder(False, comment=str(exc))

    def modify_sl_tp(self, position_id: str, sl: float, tp: float) -> BrokerOrder:
        if not self._connected or not self._client:
            return BrokerOrder(False, comment="Not connected")
        try:
            body: Dict = {}
            if sl > 0:
                body["stopLoss"]   = {"price": str(round(sl, 5)), "timeInForce": "GTC"}
            if tp > 0:
                body["takeProfit"] = {"price": str(round(tp, 5)), "timeInForce": "GTC"}
            req  = trades.TradeCRCDO(self._account_id, position_id, data=body)
            resp = self._client.request(req)
            log.info("OANDA SL/TP modified: trade_id=%s sl=%.5f tp=%.5f", position_id, sl, tp)
            return BrokerOrder(True, order_id=position_id, comment="modified")
        except V20Error as exc:
            log.error("Modify SL/TP failed: %s", exc)
            return BrokerOrder(False, comment=str(exc))

    # ──────────────────────────────────────────────────────────────────────────
    # Account & price queries
    # ──────────────────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> List[BrokerPosition]:
        if not self._connected or not self._client:
            return []
        try:
            req  = trades.OpenTrades(self._account_id)
            resp = self._client.request(req)
            result = []
            for t in resp.get("trades", []):
                instr    = t["instrument"]
                bot_sym  = self._oanda_to_bot_symbol(instr)
                if symbol and bot_sym != symbol:
                    continue
                units    = float(t["currentUnits"])
                direction= 1 if units > 0 else -1
                sl_price = float(t.get("stopLossOrder", {}).get("price", 0))
                tp_price = float(t.get("takeProfitOrder", {}).get("price", 0))
                result.append(BrokerPosition(
                    position_id  = t["id"],
                    symbol       = bot_sym,
                    direction    = direction,
                    volume       = abs(units) / LOT_TO_UNITS,
                    entry_price  = float(t["price"]),
                    current_price= float(t.get("currentPrice", t["price"])),
                    unrealised_pl= float(t.get("unrealizedPL", 0)),
                    sl           = sl_price,
                    tp           = tp_price,
                ))
            return result
        except V20Error as exc:
            log.error("get_open_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> float:
        try:
            req  = accounts.AccountSummary(self._account_id)
            resp = self._client.request(req)
            return float(resp["account"]["balance"])
        except Exception:
            return 0.0

    def get_account_equity(self) -> float:
        try:
            req  = accounts.AccountSummary(self._account_id)
            resp = self._client.request(req)
            return float(resp["account"]["NAV"])
        except Exception:
            return 0.0

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        instrument = OANDA_INSTRUMENTS.get(symbol, symbol)
        try:
            req  = pricing.PricingInfo(self._account_id, params={"instruments": instrument})
            resp = self._client.request(req)
            prices = resp.get("prices", [])
            if not prices:
                return None
            bid = float(prices[0]["bids"][0]["price"])
            ask = float(prices[0]["asks"][0]["price"])
            return bid, ask
        except Exception as exc:
            log.warning("get_current_price failed for %s: %s", symbol, exc)
            return None

    def get_spread(self, symbol: str) -> float:
        price = self.get_current_price(symbol)
        if not price:
            return 2.0
        bid, ask = price
        pip = PIP_SIZE.get(OANDA_INSTRUMENTS.get(symbol, ""), 0.0001)
        return round((ask - bid) / pip, 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def lots_to_units(self, lots: float, symbol: str) -> int:
        """Convert lot size to OANDA units."""
        return int(lots * LOT_TO_UNITS)

    @staticmethod
    def _oanda_to_bot_symbol(instrument: str) -> str:
        reverse = {v: k for k, v in OANDA_INSTRUMENTS.items()}
        return reverse.get(instrument, instrument.replace("_", ""))

    @staticmethod
    def _price_digits(instrument: str) -> int:
        if "JPY" in instrument:
            return 3
        if instrument in ("XAU_USD", "XAG_USD"):
            return 2
        return 5
