"""
main.py — Live Trading Bot
===========================
Connects to MT5, loads trained models, and runs the trading loop.

Usage
-----
python -m mt5_bot.main --symbol XAUUSD
python -m mt5_bot.main --symbol XAUUSD --mode paper   # paper trading (safe default)
python -m mt5_bot.main --symbol XAUUSD --mode live    # LIVE real-money trading
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

from .config.settings import load_config
from .data.data_collector import MT5DataCollector
from .data.preprocessor import DataPreprocessor
from .features.feature_engineer import FeatureEngineer
from .models.ensemble_model import EnsembleModel
from .models.lstm_model import LSTMModel
from .models.transformer_model import TransformerModel
from .models.gbm_model import GBMModel
from .trading.mt5_connector import MT5Connector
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
    log.warning("Shutdown signal received. Stopping trading loop …")
    _RUNNING = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT5 AI Trading Bot")
    p.add_argument("--symbol",     default="XAUUSD",       help="Primary symbol to trade")
    p.add_argument("--tf",         default="M15",          help="Primary timeframe")
    p.add_argument("--model-dir",  default="saved_models", help="Directory with saved models")
    p.add_argument("--config",     default=None,           help="Path to config.yaml")
    p.add_argument("--mode",       default=None,           help="Override trading mode: paper|live")
    p.add_argument("--close-all",  action="store_true",    help="Close all open positions and exit")
    return p.parse_args()


def main() -> None:
    global _RUNNING
    args = parse_args()

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = load_config(Path(args.config) if args.config else None)
    setup_logging(
        level=str(cfg.logging.get("level", "INFO")),
        log_dir=str(cfg.logging.get("log_dir", "logs")),
    )
    if args.mode:
        cfg._data["trading"]["mode"] = args.mode

    mode = str(cfg.trading.get("mode", "paper"))
    log.info("=" * 60)
    log.info("MT5 AI Trading Bot  |  Mode: %s  |  Symbol: %s", mode.upper(), args.symbol)
    log.info("=" * 60)

    if mode == "live":
        confirm = input("WARNING: LIVE mode will place REAL orders. Type 'YES' to confirm: ")
        if confirm.strip() != "YES":
            log.info("Aborted.")
            sys.exit(0)

    # ── Initialise components ─────────────────────────────────────────────────
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    model_dir = Path(args.model_dir)
    connector = MT5Connector(cfg)
    connector.connect()

    collector = MT5DataCollector(cfg)
    collector.connect()

    balance  = connector.get_account_balance() or float(cfg.backtesting.get("initial_balance", 10_000))
    risk_mgr = RiskManager(cfg, balance)

    order_mgr = OrderManager(cfg, connector, risk_mgr, log_dir=Path(cfg.logging.get("log_dir", "logs")))
    perf      = PerformanceTracker(initial_balance=balance)

    # ── Load models ───────────────────────────────────────────────────────────
    lstm_model = LSTMModel(cfg)
    tf_model   = TransformerModel(cfg)
    gbm_model  = GBMModel(cfg)
    ens_model  = EnsembleModel(cfg)

    try:
        feat_df_init = FeatureEngineer(cfg).build(
            collector.get_rates(args.symbol, args.tf, 500)
        )
        preproc = DataPreprocessor(cfg)
        preproc.prepare(feat_df_init)  # fit scalers

        lstm_model.load(model_dir / "lstm.pt", input_size=feat_df_init.shape[1])
        tf_model.load(model_dir / "transformer.pt")
        gbm_model.load(model_dir / "gbm.pkl")
        ens_model.load(model_dir / "ensemble.pkl")
        # Attach base models for live ensemble inference
        ens_model.lstm        = lstm_model
        ens_model.transformer = tf_model
        ens_model.gbm         = gbm_model
    except FileNotFoundError:
        log.error("Saved models not found in '%s'. Run 'train.py' first.", model_dir)
        sys.exit(1)

    feat_eng = FeatureEngineer(cfg)
    sig_gen  = SignalGenerator(cfg, ens_model, preproc, feat_eng)

    # ── Retraining scheduler ──────────────────────────────────────────────────
    def full_retrain():
        log.info("Full retraining triggered.")
        from .train import main as train_main
        # In a real deployment, call the train pipeline here

    def fine_tune(n_epochs: int):
        log.info("Incremental retraining for %d epochs.", n_epochs)

    retrain_sched = RetrainingScheduler(cfg, full_retrain, fine_tune, perf, model_dir)

    # ── Close-all shortcut ────────────────────────────────────────────────────
    if args.close_all:
        log.warning("--close-all: closing all open positions.")
        order_mgr.close_all()
        perf.log_summary()
        connector.disconnect()
        collector.disconnect()
        sys.exit(0)

    # ── Main trading loop ─────────────────────────────────────────────────────
    interval = int(cfg.trading.get("check_interval_seconds", 15))
    log.info("Trading loop started. Check interval: %ds. Press Ctrl+C to stop.", interval)

    while _RUNNING:
        try:
            # Fetch latest data
            df = collector.get_rates(args.symbol, args.tf, int(cfg.data.get("live_bars", 500)),
                                     use_cache=False)
            if df is None or df.empty:
                log.warning("No data received — waiting …")
                time.sleep(interval)
                continue

            # Feature engineering
            feat_df = feat_eng.build(df)

            # Generate signal
            spread = connector.get_spread(args.symbol)
            signal_obj = sig_gen.generate(args.symbol, df, spread)

            # ATR for risk/trailing
            last_row = feat_df.iloc[-1]
            atr      = float(last_row.get("atr", float(df.iloc[-1]["close"]) * 0.001))
            entry    = float(df.iloc[-1]["close"])
            bid, ask = connector.get_current_price(args.symbol) or (entry, entry)

            # Risk evaluation
            if signal_obj.direction != 0:
                decision = risk_mgr.evaluate_trade(
                    symbol=args.symbol,
                    direction=signal_obj.direction,
                    entry=ask if signal_obj.direction == 1 else bid,
                    atr=atr,
                    spread=spread,
                    confidence=signal_obj.confidence,
                )
                order_mgr.execute_signal(signal_obj, decision)

            # Monitor existing positions (trailing stop update)
            current_prices = {args.symbol: entry}
            atr_map        = {args.symbol: atr}
            order_mgr.monitor(current_prices, atr_map)

            # Retraining check
            retrain_sched.record_new_bar()
            retrain_sched.check_and_retrain()

            # Log performance every 100 bars
            if retrain_sched._new_samples % 100 == 0:
                perf.log_summary()

            time.sleep(interval)

        except KeyboardInterrupt:
            _RUNNING = False
        except Exception as exc:
            log.exception("Unexpected error in trading loop: %s", exc)
            time.sleep(interval * 2)

    # ── Graceful shutdown ────────────────────────────────────────────────────
    log.info("Shutting down …")
    summary = order_mgr.get_summary()
    log.info("Session summary: %s", summary)
    perf.log_summary()

    connector.disconnect()
    collector.disconnect()
    log.info("Bot stopped cleanly.")


if __name__ == "__main__":
    main()
