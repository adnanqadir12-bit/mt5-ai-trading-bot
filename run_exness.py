"""
run_exness.py — Exness Trading Bot (Mac-Native)
================================================
Trades your Exness MT5 account from macOS.
No MetaTrader installed. No Windows needed.

Connection path:
  Your Mac  ──▶  MetaAPI Cloud  ──▶  Exness MT5  ──▶  Markets

Rules enforced automatically:
  ✓ Stop Loss    : 1% of entry price
  ✓ Take Profit  : 3% of entry price  (1:3 R:R)
  ✓ Max positions: 1 at a time
  ✓ Max trades   : 3 per day
  ✓ Daily DD     : pause at -5%
  ✓ Total DD     : halt at -15%

Usage
-----
# Paper mode first (ALWAYS test before going live)
python run_exness.py --symbol XAUUSD --mode paper

# Live mode (real Exness account, real money)
python run_exness.py --symbol XAUUSD --mode live
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

# ─── package imports ──────────────────────────────────────────────────────────
from mt5_bot.config.settings import load_config
from mt5_bot.data.market_data_provider import MarketDataProvider
from mt5_bot.data.preprocessor import DataPreprocessor
from mt5_bot.features.feature_engineer import FeatureEngineer
from mt5_bot.models.ensemble_model import EnsembleModel
from mt5_bot.models.lstm_model import LSTMModel
from mt5_bot.models.transformer_model import TransformerModel
from mt5_bot.models.gbm_model import GBMModel
from mt5_bot.trading.metaapi_connector import MetaAPIConnector
from mt5_bot.trading.paper_connector import PaperConnector
from mt5_bot.trading.signal_generator import SignalGenerator
from mt5_bot.trading.order_manager import OrderManager
from mt5_bot.risk.risk_manager import RiskManager
from mt5_bot.retraining.scheduler import RetrainingScheduler
from mt5_bot.utils.logger import setup_logging
from mt5_bot.utils.metrics import PerformanceTracker

log = logging.getLogger(__name__)
_RUNNING = True


def _shutdown(signum, frame):
    global _RUNNING
    log.warning("Shutdown signal received — stopping bot cleanly …")
    _RUNNING = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exness AI Trading Bot — Mac Native",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_exness.py --symbol XAUUSD --mode paper
  python run_exness.py --symbol XAUUSD --mode live
  python run_exness.py --symbol EURUSD --mode live --tf H1
        """
    )
    p.add_argument("--symbol",    default="XAUUSD",        help="Symbol to trade (default: XAUUSD)")
    p.add_argument("--tf",        default="H1",            help="Timeframe: M15, H1, H4 (default: H1)")
    p.add_argument("--mode",      default="paper",         help="paper | live (default: paper)")
    p.add_argument("--model-dir", default="saved_models",  help="Path to trained models")
    p.add_argument("--close-all", action="store_true",     help="Close all open positions and exit")
    return p.parse_args()


def main() -> None:
    global _RUNNING
    args = parse_args()

    cfg = load_config()
    setup_logging(
        level  = str(cfg.logging.get("level", "INFO")),
        log_dir= str(cfg.logging.get("log_dir", "logs")),
    )

    log.info("=" * 65)
    log.info("  Exness AI Trading Bot (Mac-Native)")
    log.info("  Symbol : %s  |  TF : %s  |  Mode : %s",
             args.symbol, args.tf, args.mode.upper())
    log.info("  Rules  : SL=1%%  TP=3%%  R:R=1:3  Max 1 trade at a time  Max 3/day")
    log.info("=" * 65)

    # ── Live trading confirmation ──────────────────────────────────────────────
    if args.mode == "live":
        print("\n" + "=" * 65)
        print("  WARNING: LIVE MODE — REAL MONEY ON YOUR EXNESS ACCOUNT")
        print("  This bot will place real trades automatically.")
        print("  Make sure you have tested with --mode paper first.")
        print("=" * 65)
        confirm = input("\n  Type  YES  to confirm live trading: ").strip()
        if confirm != "YES":
            print("Cancelled. Run with --mode paper to test safely.")
            sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── Broker connector ──────────────────────────────────────────────────────
    if args.mode == "live":
        broker = MetaAPIConnector(
            token      = str(cfg.metaapi.get("token", "")),
            account_id = str(cfg.metaapi.get("account_id", "")),
        )
        log.info("Connecting to Exness via MetaAPI …")
    else:
        balance_cfg = float(cfg.backtesting.get("initial_balance", 10_000))
        broker = PaperConnector(initial_balance=balance_cfg, spread_pips=3.0)
        log.info("Running in PAPER mode (no real orders placed).")

    if not broker.connect():
        log.error(
            "Could not connect to broker.\n"
            "  For paper mode: make sure yfinance is installed (pip install yfinance)\n"
            "  For live mode:  check METAAPI_TOKEN and METAAPI_ACCOUNT_ID in your .env"
        )
        sys.exit(1)

    # ── Market data provider (yfinance — free) ────────────────────────────────
    data_prov = MarketDataProvider(cfg)

    # ── Load trained models ───────────────────────────────────────────────────
    model_dir = Path(args.model_dir)
    log.info("Loading models from %s …", model_dir)

    init_df = data_prov.get_rates(args.symbol, args.tf, n_bars=300)
    if init_df is None or init_df.empty:
        init_df = data_prov.generate_synthetic(args.symbol, args.tf, 300)

    feat_eng  = FeatureEngineer(cfg)
    feat_init = feat_eng.build(init_df)
    preproc   = DataPreprocessor(cfg)
    preproc.prepare(feat_init)

    lstm_m = LSTMModel(cfg)
    tf_m   = TransformerModel(cfg)
    gbm_m  = GBMModel(cfg)
    ens_m  = EnsembleModel(cfg)

    try:
        lstm_m.load(model_dir / "lstm.pt",        input_size=feat_init.shape[1])
        tf_m.load(model_dir  / "transformer.pt")
        gbm_m.load(model_dir / "gbm.pkl")
        ens_m.load(model_dir / "ensemble.pkl")
        ens_m.lstm        = lstm_m
        ens_m.transformer = tf_m
        ens_m.gbm         = gbm_m
        log.info("All models loaded.")
    except FileNotFoundError:
        log.error(
            "\nTrained models not found in '%s'.\n"
            "Train first by running:\n"
            "  python train_exness.py --symbol %s --tf %s\n",
            model_dir, args.symbol, args.tf,
        )
        sys.exit(1)

    # ── Risk / order management ────────────────────────────────────────────────
    balance   = broker.get_account_balance() or 10_000.0
    log.info("Account balance: %.2f", balance)

    risk_mgr  = RiskManager(cfg, balance)
    order_mgr = OrderManager(
        cfg, broker, risk_mgr,
        log_dir=Path(cfg.logging.get("log_dir", "logs")),
    )
    sig_gen   = SignalGenerator(cfg, ens_m, preproc, feat_eng)
    perf      = PerformanceTracker(initial_balance=balance)

    # ── Retraining scheduler ──────────────────────────────────────────────────
    retrain = RetrainingScheduler(
        cfg,
        train_fn    = lambda: log.info("Retraining triggered — run train_exness.py"),
        fine_tune_fn= lambda n: log.info("Fine-tune triggered (%d epochs)", n),
        perf_tracker= perf,
        model_dir   = model_dir,
    )

    # ── Close-all shortcut ────────────────────────────────────────────────────
    if args.close_all:
        log.info("Closing all open positions …")
        order_mgr.close_all()
        broker.disconnect()
        sys.exit(0)

    # ──────────────────────────────────────────────────────────────────────────
    # Main trading loop
    # ──────────────────────────────────────────────────────────────────────────
    interval = int(cfg.trading.get("check_interval_seconds", 60))
    log.info(
        "Trading loop started (check every %ds). Ctrl+C to stop gracefully.\n"
        "Remaining trades today: %d/%d",
        interval,
        risk_mgr.get_remaining_trades_today(),
        risk_mgr.max_daily_trades,
    )

    bar_count = 0
    while _RUNNING:
        try:
            # Paper mode: check if any positions hit SL or TP
            if isinstance(broker, PaperConnector):
                broker.check_sl_tp()

            # Check if we can trade at all today
            if risk_mgr.is_halted():
                log.warning("Bot is halted (total drawdown limit reached). Sleeping …")
                time.sleep(300)
                continue

            # Fetch latest price data
            df = data_prov.get_rates(
                args.symbol, args.tf,
                n_bars  = int(cfg.data.get("live_bars", 300)),
                use_cache=False,
            )
            if df is None or df.empty:
                log.warning("No market data — retrying in %ds", interval)
                time.sleep(interval)
                continue

            # Current price and spread
            price_info = broker.get_current_price(args.symbol)
            spread     = broker.get_spread(args.symbol)
            entry      = price_info[1] if price_info else float(df.iloc[-1]["close"])

            # Compute features and ATR
            feat_df = feat_eng.build(df)
            atr     = float(feat_df.iloc[-1].get("atr", entry * 0.01))

            # Status log every 10 bars
            if bar_count % 10 == 0:
                open_pos = broker.get_open_positions()
                log.info(
                    "Status | %s=%.5f spread=%.1fpips | open=%d | "
                    "trades_today=%d/%d | equity=%.2f",
                    args.symbol, entry, spread,
                    len(open_pos),
                    risk_mgr.get_daily_trade_count(), risk_mgr.max_daily_trades,
                    broker.get_account_equity(),
                )

            # Generate signal
            signal_obj = sig_gen.generate(args.symbol, df, spread)

            # Only trade if signal exists and we're allowed
            if signal_obj.direction != 0:
                decision = risk_mgr.evaluate_trade(
                    symbol    = args.symbol,
                    direction = signal_obj.direction,
                    entry     = entry,
                    atr       = atr,
                    spread    = spread,
                    confidence= signal_obj.confidence,
                )

                if decision.allowed:
                    log.info(
                        "Signal: %s | Confidence: %.1f%% | SL: %.5f (%.2f%%) | "
                        "TP: %.5f (%.2f%%) | R:R 1:%.1f | Lots: %.2f",
                        "BUY" if signal_obj.direction == 1 else "SELL",
                        signal_obj.confidence * 100,
                        decision.sl_price, decision.sl_pct,
                        decision.tp_price, decision.tp_pct,
                        decision.rr_ratio,
                        decision.lot_size,
                    )
                    order_mgr.execute_signal(signal_obj, decision)
                else:
                    log.info("Signal blocked: %s", decision.reason)

            # Update trailing stops on open positions
            order_mgr.monitor(
                current_prices={args.symbol: entry},
                atr_map       ={args.symbol: atr},
            )

            bar_count += 1
            retrain.record_new_bar()
            retrain.check_and_retrain()

            if bar_count % 50 == 0:
                perf.log_summary()

            time.sleep(interval)

        except KeyboardInterrupt:
            _RUNNING = False
        except Exception as exc:
            log.exception("Unexpected error: %s — retrying in %ds", exc, interval * 2)
            time.sleep(interval * 2)

    # ──────────────────────────────────────────────────────────────────────────
    # Graceful shutdown
    # ──────────────────────────────────────────────────────────────────────────
    log.info("\nShutting down …")
    summary = order_mgr.get_summary()
    log.info("Session summary: %s", summary)
    perf.log_summary()
    broker.disconnect()
    log.info("Bot stopped cleanly.")


if __name__ == "__main__":
    main()
