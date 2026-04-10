"""
train_exness.py — Train Models (Mac-Native)
============================================
Fetches data from yfinance and trains all AI models.
No MT5, no Windows, no API keys needed.

Usage
-----
python train_exness.py --symbol XAUUSD --tf H1
python train_exness.py --symbol EURUSD --tf H1 --bars 2000
python train_exness.py --symbol XAUUSD --synthetic   # offline test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mt5_bot.config.settings import load_config
from mt5_bot.data.market_data_provider import MarketDataProvider
from mt5_bot.data.preprocessor import DataPreprocessor
from mt5_bot.features.feature_engineer import FeatureEngineer
from mt5_bot.models.trainer import ModelTrainer
from mt5_bot.utils.logger import setup_logging

log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train Exness AI Bot Models")
    p.add_argument("--symbol",    default="XAUUSD",       help="Symbol (e.g. XAUUSD, EURUSD)")
    p.add_argument("--tf",        default="H1",           help="Timeframe: M15, H1, H4")
    p.add_argument("--bars",      type=int, default=2000, help="Training bars (default: 2000)")
    p.add_argument("--save-dir",  default="saved_models")
    p.add_argument("--synthetic", action="store_true",    help="Use synthetic data (no internet)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = load_config()
    setup_logging(level="INFO", log_dir="logs")

    log.info("=" * 60)
    log.info("Exness AI Bot — Training Pipeline")
    log.info("Symbol: %s | TF: %s | Bars: %d", args.symbol, args.tf, args.bars)
    log.info("=" * 60)

    provider = MarketDataProvider(cfg)

    if args.synthetic:
        log.info("Using synthetic data (--synthetic)")
        df = provider.generate_synthetic(args.symbol, args.tf, args.bars)
    else:
        log.info("Fetching %d bars of %s %s from yfinance (free) …", args.bars, args.symbol, args.tf)
        df = provider.get_rates(args.symbol, args.tf, args.bars)
        if df is None or df.empty:
            log.warning("yfinance returned no data — using synthetic fallback")
            df = provider.generate_synthetic(args.symbol, args.tf, args.bars)

    log.info("Data: %d bars  (%s → %s)", len(df), df.index[0].date(), df.index[-1].date())

    # Context timeframes
    extra_dfs = {}
    for ctx_tf in ["H4", "D1"]:
        if ctx_tf != args.tf:
            try:
                ctx = provider.get_rates(args.symbol, ctx_tf, args.bars // 2)
                if ctx is not None and not ctx.empty:
                    extra_dfs[ctx_tf] = ctx
            except Exception:
                pass

    feat_eng = FeatureEngineer(cfg, extra_dfs=extra_dfs)
    feat_df  = feat_eng.build(df)
    log.info("Features: %d bars × %d features", *feat_df.shape)

    preproc = DataPreprocessor(cfg)
    (X_seq_tr, y_seq_tr), (X_seq_val, y_seq_val), (X_seq_te, y_seq_te), feat_names = \
        preproc.prepare(feat_df)
    (X_fl_tr, y_fl_tr), (X_fl_val, y_fl_val), (X_fl_te, y_fl_te), _ = \
        preproc.prepare_flat(feat_df)

    log.info("Training — seq: %d / %d / %d  flat: %d / %d / %d",
             len(X_seq_tr), len(X_seq_val), len(X_seq_te),
             len(X_fl_tr),  len(X_fl_val),  len(X_fl_te))

    trainer = ModelTrainer(cfg, save_dir=Path(args.save_dir))
    metrics = trainer.train_all(
        X_seq_tr, y_seq_tr, X_seq_val, y_seq_val, X_seq_te, y_seq_te,
        X_fl_tr,  y_fl_tr,  X_fl_val,  y_fl_val,  X_fl_te,  y_fl_te,
        feature_names=feat_names,
    )

    log.info("\nTraining complete! Model performance on test data:")
    log.info("─" * 50)
    for name, m in metrics.items():
        log.info("  %-15s  Accuracy: %.1f%%  F1: %.3f  AUC: %.3f",
                 name, m.get("accuracy", 0) * 100, m.get("f1", 0), m.get("roc_auc", 0))
    log.info("─" * 50)
    log.info("Models saved to: %s/", args.save_dir)
    log.info("\nNext step:")
    log.info("  python run_exness.py --symbol %s --mode paper", args.symbol)


if __name__ == "__main__":
    main()
