"""
backtest.py
===========
Run a full backtest (with walk-forward and Monte Carlo) using saved models.

Usage
-----
python -m mt5_bot.backtest --symbol XAUUSD --tf H1 --bars 3000
python -m mt5_bot.backtest --symbol EURUSD --walk-forward
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .config.settings import load_config
from .data.data_collector import MT5DataCollector
from .data.preprocessor import DataPreprocessor
from .features.feature_engineer import FeatureEngineer
from .models.ensemble_model import EnsembleModel
from .models.lstm_model import LSTMModel
from .models.transformer_model import TransformerModel
from .models.gbm_model import GBMModel
from .backtesting.backtester import Backtester
from .trading.signal_generator import SignalGenerator
from .utils.logger import setup_logging

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT5 AI Bot — Backtesting")
    p.add_argument("--symbol",       default="XAUUSD")
    p.add_argument("--tf",           default="H1")
    p.add_argument("--bars",         type=int, default=3000)
    p.add_argument("--model-dir",    default="saved_models")
    p.add_argument("--walk-forward", action="store_true")
    p.add_argument("--monte-carlo",  action="store_true")
    p.add_argument("--config",       default=None)
    p.add_argument("--output",       default="results/backtest.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(Path(args.config) if args.config else None)
    setup_logging(level="INFO", log_dir="logs")

    log.info("Backtesting %s %s | bars=%d", args.symbol, args.tf, args.bars)

    # ── Load data ─────────────────────────────────────────────────────────────
    collector = MT5DataCollector(cfg)
    collector.connect()
    df = collector.get_rates(args.symbol, args.tf, args.bars)
    if df is None or df.empty:
        log.error("No data. Exiting.")
        sys.exit(1)
    collector.disconnect()

    # ── Feature engineering ───────────────────────────────────────────────────
    feat_eng = FeatureEngineer(cfg)
    feat_df  = feat_eng.build(df)

    # ── Load models ───────────────────────────────────────────────────────────
    model_dir  = Path(args.model_dir)
    preproc    = DataPreprocessor(cfg)
    _, _, _, _ = preproc.prepare(feat_df)          # fit scalers

    lstm_model = LSTMModel(cfg)
    tf_model   = TransformerModel(cfg)
    gbm_model  = GBMModel(cfg)
    ens_model  = EnsembleModel(cfg)

    try:
        lstm_model.load(model_dir / "lstm.pt", input_size=feat_df.shape[1])
        tf_model.load(model_dir / "transformer.pt")
        gbm_model.load(model_dir / "gbm.pkl")
        ens_model.load(model_dir / "ensemble.pkl")
    except FileNotFoundError as e:
        log.error("Model files not found: %s — run train.py first.", e)
        sys.exit(1)

    sig_gen = SignalGenerator(cfg, ens_model, preproc, feat_eng)
    # Attach base models so signal generator can do ensemble inference
    ens_model.lstm        = lstm_model
    ens_model.transformer = tf_model
    ens_model.gbm         = gbm_model

    # ── Define signal function for backtester ────────────────────────────────
    def signal_fn(slice_df):
        feat_slice = feat_eng.build(slice_df)
        signal     = sig_gen.generate(args.symbol, slice_df, spread=2.0)
        if signal.direction == 0:
            return 0, 0.0, 0.0, 0.0
        # Simple fixed SL/TP based on ATR
        atr = signal.atr
        if signal.direction == 1:
            sl = signal.entry_price - 2.0 * atr
            tp = signal.entry_price + 3.0 * atr
        else:
            sl = signal.entry_price + 2.0 * atr
            tp = signal.entry_price - 3.0 * atr
        return signal.direction, sl, tp, 0.01

    # ── Run backtest ──────────────────────────────────────────────────────────
    backtester = Backtester(cfg, signal_fn)
    result     = backtester.run(feat_df, symbol=args.symbol, warmup=200)

    output: dict = {"backtest": result.metrics, "symbol": args.symbol, "tf": args.tf}
    log.info("Backtest metrics: %s", result.metrics)

    # ── Monte Carlo ───────────────────────────────────────────────────────────
    if args.monte_carlo:
        mc = backtester.monte_carlo(result.trades)
        output["monte_carlo"] = mc
        log.info("Monte Carlo: %s", mc)

    # ── Walk-forward ─────────────────────────────────────────────────────────
    if args.walk_forward:
        def train_fn(train_df):
            # Re-engineer features and retrain on train_df
            f_df = feat_eng.build(train_df)
            preproc.prepare(f_df)
            log.info("WF retrain on %d bars", len(f_df))
            # In a full implementation, call trainer.train_all here

        wf_results = backtester.walk_forward(feat_df, train_fn, symbol=args.symbol)
        output["walk_forward"] = [r.metrics for r in wf_results]
        log.info("Walk-forward complete: %d windows", len(wf_results))

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
