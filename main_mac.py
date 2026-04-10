"""
main_mac.py — Mac-Native Live Trading Bot
==========================================
Runs completely on macOS. No MetaTrader 5 / Windows required.

Data    : yfinance (free) or Twelve Data
Broker  : OANDA v20 REST API (demo or live) OR pure paper trading

Usage
-----
# Paper trading — no accounts needed, safe to test
python -m mt5_bot.main_mac --symbol XAUUSD --broker paper

# OANDA demo account (free, real market prices, fake money)
python -m mt5_bot.main_mac --symbol XAUUSD --broker oanda --mode practice

# OANDA live account (REAL MONEY — be careful)
python -m mt5_bot.main_mac --symbol XAUUSD --broker oanda --mode live

Stop with Ctrl+C — closes gracefully.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

from .config.settings import load_config
from .data.market_data_provider import MarketDataProvider
from .data.preprocessor import DataPreprocessor
from .features.feature_engineer import FeatureEngineer
from .models.ensemble_model import EnsembleModel
from .models.lstm_model import LSTMModel
from .models.transformer_model import TransformerModel
from .models.gbm_model import GBMModel
from .trading.oanda_connector import OANDAConnector
from .trading.paper_connector import PaperConnector
from .trading.signal_generator import SignalGenerator
from .trading.order_manager import OrderManager
from .risk.risk_manager import RiskManager
from .retraining.scheduler import RetrainingScheduler
from .utils.logger import setup_logging
from .utils.metrics import PerformanceTracker

log = logging.getLogger(__name__)
_RUNNING = True


def _shutdown(signum, frame):
    global _RUNNING
    log.warning("Shutdown signal — stopping bot …")
    _RUNNING = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT5 AI Bot — Mac Native")
    p.add_argument("--symbol",    default="XAUUSD",       help="Symbol to trade")
    p.add_argument("--tf",        default="M15",          help="Primary timeframe")
    p.add_argument("--broker",    default="paper",        help="paper | oanda")
    p.add_argument("--mode",      default="practice",     help="practice | live (OANDA env)")
    p.add_argument("--model-dir", default="saved_models", help="Saved model directory")
    p.add_argument("--config",    default=None)
    p.add_argument("--close-all", action="store_true",    help="Close all positions and exit")
    return p.parse_args()


def main() -> None:
    global _RUNNING
    args = parse_args()

    cfg = load_config(Path(args.config) if args.config else None)
    setup_logging(
        level=str(cfg.logging.get("level", "INFO")),
        log_dir=str(cfg.logging.get("log_dir", "logs")),
    )

    log.info("=" * 60)
    log.info("MT5 AI Bot (Mac-Native)  |  Broker: %s  |  Symbol: %s",
             args.broker.upper(), args.symbol)
    log.info("=" * 60)

    # ── Safety check for live money ───────────────────────────────────────────
    if args.broker == "oanda" and args.mode == "live":
        confirm = input(
            "\n⚠️  WARNING: LIVE mode will place REAL orders with REAL money.\n"
            "   Type YES to confirm, anything else to cancel: "
        )
        if confirm.strip() != "YES":
            log.info("Cancelled.")
            sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Broker connector ─────────────────────────────────────────────────────
    if args.broker == "oanda":
        broker = OANDAConnector(
            api_key    = str(cfg.oanda.get("api_key", "")),
            account_id = str(cfg.oanda.get("account_id", "")),
            environment= args.mode,
        )
    else:
        broker = PaperConnector(
            initial_balance=float(cfg.backtesting.get("initial_balance", 10_000)),
            spread_pips=2.0,
        )

    if not broker.connect():
        log.error("Broker connection failed. Check your credentials in .env")
        sys.exit(1)

    # ── Market data provider ──────────────────────────────────────────────────
    twelve_key  = str(cfg.data_provider.get("twelve_data_key", ""))
    data_prov   = MarketDataProvider(cfg, twelve_data_key=twelve_key)

    # ── Load models ───────────────────────────────────────────────────────────
    model_dir   = Path(args.model_dir)
    lstm_model  = LSTMModel(cfg)
    tf_model    = TransformerModel(cfg)
    gbm_model   = GBMModel(cfg)
    ens_model   = EnsembleModel(cfg)

    # Fit preprocessor scalers on recent data
    log.info("Loading market data to initialise scalers …")
    init_df   = data_prov.get_rates(args.symbol, args.tf, n_bars=500)
    if init_df.empty:
        log.warning("No live data — using synthetic data for scaler init")
        init_df = data_prov.generate_synthetic(args.symbol, args.tf, 500)

    feat_eng  = FeatureEngineer(cfg)
    feat_init = feat_eng.build(init_df)
    preproc   = DataPreprocessor(cfg)
    preproc.prepare(feat_init)

    try:
        lstm_model.load(model_dir / "lstm.pt", input_size=feat_init.shape[1])
        tf_model.load(model_dir / "transformer.pt")
        gbm_model.load(model_dir / "gbm.pkl")
        ens_model.load(model_dir / "ensemble.pkl")
        ens_model.lstm        = lstm_model
        ens_model.transformer = tf_model
        ens_model.gbm         = gbm_model
        log.info("Models loaded successfully.")
    except FileNotFoundError:
        log.error(
            "Trained models not found in '%s'.\n"
            "Run first:  python -m mt5_bot.train_mac --symbol %s --tf %s",
            model_dir, args.symbol, args.tf,
        )
        sys.exit(1)

    # ── Risk & order management ───────────────────────────────────────────────
    balance   = broker.get_account_balance() or 10_000.0
    risk_mgr  = RiskManager(cfg, balance)
    order_mgr = OrderManager(
        cfg, broker, risk_mgr,
        log_dir=Path(cfg.logging.get("log_dir", "logs")),
    )
    perf      = PerformanceTracker(initial_balance=balance)
    sig_gen   = SignalGenerator(cfg, ens_model, preproc, feat_eng)

    # ── Retraining ────────────────────────────────────────────────────────────
    def full_retrain():
        log.info("Triggering full retraining …")

    def fine_tune(n):
        log.info("Incremental fine-tune for %d epochs.", n)

    retrain = RetrainingScheduler(cfg, full_retrain, fine_tune, perf, model_dir)

    # ── Close-all shortcut ────────────────────────────────────────────────────
    if args.close_all:
        order_mgr.close_all()
        broker.disconnect()
        sys.exit(0)

    # ── Main loop ─────────────────────────────────────────────────────────────
    interval = int(cfg.trading.get("check_interval_seconds", 15))
    log.info("Trading loop running (interval=%ds). Press Ctrl+C to stop.", interval)

    bar_count = 0
    while _RUNNING:
        try:
            # Paper connector: check SL/TP against live prices
            if isinstance(broker, PaperConnector):
                broker.check_sl_tp()

            # Fetch latest data
            df = data_prov.get_rates(
                args.symbol, args.tf,
                n_bars=int(cfg.data.get("live_bars", 300)),
                use_cache=False,
            )
            if df is None or df.empty:
                log.warning("No data received — retrying in %ds", interval)
                time.sleep(interval)
                continue

            # Get current price and spread
            price_info = broker.get_current_price(args.symbol)
            spread     = broker.get_spread(args.symbol)
            entry      = price_info[1] if price_info else float(df.iloc[-1]["close"])

            # Generate signal
            signal_obj = sig_gen.generate(args.symbol, df, spread)

            # ATR for risk calculation
            feat_df = feat_eng.build(df)
            atr     = float(feat_df.iloc[-1].get("atr", entry * 0.001))

            if signal_obj.direction != 0:
                decision = risk_mgr.evaluate_trade(
                    symbol    = args.symbol,
                    direction = signal_obj.direction,
                    entry     = entry,
                    atr       = atr,
                    spread    = spread,
                    confidence= signal_obj.confidence,
                )
                # Convert lot_size to OANDA units if using OANDA
                if isinstance(broker, OANDAConnector):
                    decision.lot_size = broker.lots_to_units(decision.lot_size, args.symbol)

                order_mgr.execute_signal(signal_obj, decision)

            # Monitor trailing stops
            order_mgr.monitor(
                current_prices={args.symbol: entry},
                atr_map       ={args.symbol: atr},
            )

            bar_count += 1
            retrain.record_new_bar()
            retrain.check_and_retrain()

            if bar_count % 100 == 0:
                perf.log_summary()
                log.info("Equity: %.2f | Open positions: %d",
                         broker.get_account_equity(), len(broker.get_open_positions()))

            time.sleep(interval)

        except KeyboardInterrupt:
            _RUNNING = False
        except Exception as exc:
            log.exception("Error in trading loop: %s", exc)
            time.sleep(interval * 2)

    # ── Shutdown ──────────────────────────────────────────────────────────────
    log.info("Shutting down …")
    summary = order_mgr.get_summary()
    log.info("Session summary: %s", summary)
    perf.log_summary()
    broker.disconnect()
    log.info("Bot stopped.")


if __name__ == "__main__":
    main()
