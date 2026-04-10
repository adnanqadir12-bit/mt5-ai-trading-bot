"""
MetaAPIConnector
================
Connects your Exness MT5 account to the bot via MetaAPI cloud.
Works 100% on macOS — no Windows, no MT5 install needed.

How it works
------------
MetaAPI hosts a real MT5 terminal in the cloud, connected to your Exness
account. Your Mac talks to MetaAPI via REST API. MetaAPI talks to Exness MT5.

  Your Mac (Python bot)  ──REST──▶  MetaAPI Cloud  ──MT5──▶  Exness

Setup (takes ~5 minutes)
------------------------
1. Go to https://metaapi.cloud  →  Sign up free
2. Dashboard → MetaTrader Accounts → Add Account
   - Platform:  MetaTrader 5
   - Login:     Your Exness account number
   - Password:  Your Exness MT5 password
   - Server:    Your Exness server (e.g. Exness-MT5Real7)
3. Wait ~2 minutes for the account to sync
4. Dashboard → API Access → copy your TOKEN
5. On your account card → copy the ACCOUNT ID
6. Add to your .env file:
      METAAPI_TOKEN=your_token_here
      METAAPI_ACCOUNT_ID=your_account_id_here

Free tier limits
----------------
- 2 MetaTrader accounts
- Full REST + WebSocket access
- No trade volume limits
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

from .broker_base import BrokerBase, BrokerOrder, BrokerPosition

log = logging.getLogger(__name__)

try:
    from metaapi_cloud_sdk import MetaApi
    METAAPI_AVAILABLE = True
except ImportError:
    METAAPI_AVAILABLE = False
    log.warning(
        "metaapi_cloud_sdk not installed.\n"
        "Run:  pip install metaapi_cloud_sdk"
    )


# Symbol map: bot name → MT5 symbol as used by Exness
EXNESS_SYMBOLS: Dict[str, str] = {
    "XAUUSD": "XAUUSDm",    # Exness uses XAUUSDm for gold (micro)
    "EURUSD": "EURUSDm",
    "GBPUSD": "GBPUSDm",
    "USDJPY": "USDJPYm",
    "AUDUSD": "AUDUSDm",
    "USDCAD": "USDCADm",
    "USDCHF": "USDCHFm",
    "NZDUSD": "NZDUSDm",
    "EURJPY": "EURJPYm",
    "GBPJPY": "GBPJPYm",
}

# Some Exness account types use plain symbols (no trailing 'm')
# The connector will auto-detect which format your account uses.
EXNESS_SYMBOLS_PLAIN: Dict[str, str] = {k: k for k in EXNESS_SYMBOLS}


def _run(coro):
    """Run an async coroutine from synchronous code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


class MetaAPIConnector(BrokerBase):
    """
    Synchronous wrapper around the async MetaAPI Python SDK.
    Connects your Exness account to the bot on Mac — no MT5 needed.
    """

    def __init__(
        self,
        token:      Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> None:
        self._token      = token      or os.getenv("METAAPI_TOKEN", "")
        self._account_id = account_id or os.getenv("METAAPI_ACCOUNT_ID", "")
        self._api        = None
        self._account    = None
        self._connection = None
        self._connected  = False
        self._symbol_fmt = "micro"   # "micro" (XAUUSDm) or "plain" (XAUUSD)

    # ──────────────────────────────────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        if not METAAPI_AVAILABLE:
            log.error(
                "metaapi_cloud_sdk not installed.\n"
                "Fix: pip install metaapi_cloud_sdk"
            )
            return False
        if not self._token or not self._account_id:
            log.error(
                "MetaAPI credentials missing.\n"
                "Add to .env:\n"
                "  METAAPI_TOKEN=<your token from metaapi.cloud>\n"
                "  METAAPI_ACCOUNT_ID=<your account ID from metaapi.cloud>"
            )
            return False
        try:
            result = _run(self._async_connect())
            return result
        except Exception as exc:
            log.error("MetaAPI connection failed: %s", exc)
            return False

    async def _async_connect(self) -> bool:
        self._api     = MetaApi(self._token)
        self._account = await self._api.metatrader_account_api.get_account(self._account_id)

        state = self._account.state
        if state not in ("DEPLOYED", "DEPLOYING"):
            log.info("Deploying MetaAPI account (first time may take 2–3 min) …")
            await self._account.deploy()

        log.info("Waiting for MetaAPI account to connect to Exness …")
        await self._account.wait_connected(timeout_in_seconds=120)

        self._connection = self._account.get_rpc_connection()
        await self._connection.connect()
        await self._connection.wait_synchronized(timeout_in_seconds=60)

        info = await self._connection.get_account_information()
        log.info(
            "Connected to Exness via MetaAPI | "
            "Account: %s | Balance: %.2f %s | Leverage: 1:%s",
            info.get("login"), info.get("balance"),
            info.get("currency"), info.get("leverage"),
        )
        self._connected = True

        # Auto-detect symbol format (XAUUSDm vs XAUUSD)
        await self._detect_symbol_format()
        return True

    async def _detect_symbol_format(self) -> None:
        """Check whether this Exness account uses 'XAUUSDm' or 'XAUUSD' format."""
        try:
            symbols = await self._connection.get_symbols()
            symbol_list = [s.get("symbol", "") for s in (symbols or [])]
            if "XAUUSDm" in symbol_list:
                self._symbol_fmt = "micro"
                log.info("Symbol format: micro (XAUUSDm)")
            else:
                self._symbol_fmt = "plain"
                log.info("Symbol format: plain (XAUUSD)")
        except Exception:
            log.warning("Could not detect symbol format — defaulting to micro (XAUUSDm)")

    def disconnect(self) -> None:
        if self._connection:
            try:
                _run(self._connection.close())
            except Exception:
                pass
        if self._api:
            try:
                _run(self._api.close())
            except Exception:
                pass
        self._connected = False
        log.info("MetaAPI disconnected.")

    # ──────────────────────────────────────────────────────────────────────────
    # Symbol helper
    # ──────────────────────────────────────────────────────────────────────────

    def _sym(self, symbol: str) -> str:
        """Convert bot symbol → Exness MT5 symbol string."""
        if self._symbol_fmt == "micro":
            return EXNESS_SYMBOLS.get(symbol, symbol + "m")
        return EXNESS_SYMBOLS_PLAIN.get(symbol, symbol)

    # ──────────────────────────────────────────────────────────────────────────
    # Order placement
    # ──────────────────────────────────────────────────────────────────────────

    def buy(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return _run(self._async_market_order(symbol, units, sl, tp, "ORDER_TYPE_BUY"))

    def sell(
        self, symbol: str, units: float,
        sl: float = 0.0, tp: float = 0.0,
    ) -> BrokerOrder:
        return _run(self._async_market_order(symbol, units, sl, tp, "ORDER_TYPE_SELL"))

    async def _async_market_order(
        self, symbol: str, volume: float, sl: float, tp: float, order_type: str
    ) -> BrokerOrder:
        if not self._connected or self._connection is None:
            return BrokerOrder(False, comment="Not connected")
        try:
            mt5_symbol = self._sym(symbol)
            options = {}
            if sl > 0:
                options["stopLoss"] = round(sl, self._digits(symbol))
            if tp > 0:
                options["takeProfit"] = round(tp, self._digits(symbol))

            if order_type == "ORDER_TYPE_BUY":
                result = await self._connection.create_market_buy_order(
                    mt5_symbol, volume, **options
                )
            else:
                result = await self._connection.create_market_sell_order(
                    mt5_symbol, volume, **options
                )

            order_id = result.get("orderId", result.get("positionId", ""))
            log.info(
                "Exness order placed | %s %s | vol=%.2f sl=%.5f tp=%.5f | id=%s",
                order_type.replace("ORDER_TYPE_", ""), symbol,
                volume, sl, tp, order_id,
            )
            return BrokerOrder(True, order_id=str(order_id), volume=volume, comment="filled")
        except Exception as exc:
            log.error("Order failed for %s: %s", symbol, exc)
            return BrokerOrder(False, comment=str(exc))

    # ──────────────────────────────────────────────────────────────────────────
    # Position management
    # ──────────────────────────────────────────────────────────────────────────

    def close_position(self, position_id: str) -> BrokerOrder:
        return _run(self._async_close(position_id))

    async def _async_close(self, position_id: str) -> BrokerOrder:
        if not self._connected:
            return BrokerOrder(False, comment="Not connected")
        try:
            result = await self._connection.close_position(position_id)
            log.info("Position closed: %s", position_id)
            return BrokerOrder(True, order_id=position_id, comment="closed")
        except Exception as exc:
            log.error("Close failed for %s: %s", position_id, exc)
            return BrokerOrder(False, comment=str(exc))

    def modify_sl_tp(self, position_id: str, sl: float, tp: float) -> BrokerOrder:
        return _run(self._async_modify(position_id, sl, tp))

    async def _async_modify(self, position_id: str, sl: float, tp: float) -> BrokerOrder:
        if not self._connected:
            return BrokerOrder(False, comment="Not connected")
        try:
            await self._connection.modify_position(
                position_id,
                stop_loss=sl if sl > 0 else None,
                take_profit=tp if tp > 0 else None,
            )
            log.info("Modified %s | sl=%.5f tp=%.5f", position_id, sl, tp)
            return BrokerOrder(True, order_id=position_id, comment="modified")
        except Exception as exc:
            log.error("Modify failed: %s", exc)
            return BrokerOrder(False, comment=str(exc))

    # ──────────────────────────────────────────────────────────────────────────
    # Account & price queries
    # ──────────────────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> List[BrokerPosition]:
        return _run(self._async_get_positions(symbol))

    async def _async_get_positions(self, symbol: Optional[str]) -> List[BrokerPosition]:
        if not self._connected:
            return []
        try:
            raw = await self._connection.get_positions()
            result = []
            for p in (raw or []):
                mt5_sym = p.get("symbol", "")
                bot_sym = self._mt5_to_bot_symbol(mt5_sym)
                if symbol and bot_sym != symbol:
                    continue
                direction = 1 if p.get("type") == "POSITION_TYPE_BUY" else -1
                result.append(BrokerPosition(
                    position_id  = p.get("id", ""),
                    symbol       = bot_sym,
                    direction    = direction,
                    volume       = float(p.get("volume", 0)),
                    entry_price  = float(p.get("openPrice", 0)),
                    current_price= float(p.get("currentPrice", 0)),
                    unrealised_pl= float(p.get("profit", 0)),
                    sl           = float(p.get("stopLoss", 0) or 0),
                    tp           = float(p.get("takeProfit", 0) or 0),
                ))
            return result
        except Exception as exc:
            log.error("get_positions failed: %s", exc)
            return []

    def get_account_balance(self) -> float:
        return _run(self._async_balance())

    async def _async_balance(self) -> float:
        if not self._connected:
            return 0.0
        try:
            info = await self._connection.get_account_information()
            return float(info.get("balance", 0))
        except Exception:
            return 0.0

    def get_account_equity(self) -> float:
        return _run(self._async_equity())

    async def _async_equity(self) -> float:
        if not self._connected:
            return 0.0
        try:
            info = await self._connection.get_account_information()
            return float(info.get("equity", 0))
        except Exception:
            return 0.0

    def get_current_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        return _run(self._async_price(symbol))

    async def _async_price(self, symbol: str) -> Optional[Tuple[float, float]]:
        if not self._connected:
            return None
        try:
            mt5_sym = self._sym(symbol)
            price   = await self._connection.get_symbol_price(mt5_sym)
            return float(price.get("bid", 0)), float(price.get("ask", 0))
        except Exception as exc:
            log.warning("get_current_price failed for %s: %s", symbol, exc)
            return None

    def get_spread(self, symbol: str) -> float:
        price = self.get_current_price(symbol)
        if not price:
            return 2.0
        bid, ask = price
        pip = self._pip_value(symbol)
        return round((ask - bid) / pip, 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _mt5_to_bot_symbol(self, mt5_sym: str) -> str:
        """XAUUSDm → XAUUSD"""
        reverse_micro = {v: k for k, v in EXNESS_SYMBOLS.items()}
        reverse_plain = {v: k for k, v in EXNESS_SYMBOLS_PLAIN.items()}
        return reverse_micro.get(mt5_sym) or reverse_plain.get(mt5_sym) or mt5_sym

    @staticmethod
    def _pip_value(symbol: str) -> float:
        if "JPY" in symbol or "XAU" in symbol:
            return 0.01
        return 0.0001

    @staticmethod
    def _digits(symbol: str) -> int:
        if "JPY" in symbol:
            return 3
        if "XAU" in symbol:
            return 2
        return 5
