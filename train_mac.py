"""
train_mac.py — Mac-Native Training Script
==========================================
Trains all models (LSTM, Transformer, LightGBM, Ensemble) using
yfinance data. No MT5 / Windows required.

Usage
-----
# Train on XAUUSD H1 (fetches 2 years of free data from yfinance)
python -m mt5_bot.train_mac --symbol XAUUSD --tf H1

# Train on EURUSD M15 with more bars
python -m mt5_bot.train_mac --symbol EURUSD --tf M15 --bars 3000

# Quick test run with synthetic data (no internet needed)
python -m mt5_bot.train_mac --symbol XAUUSD --synthetic
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config.settings import load_config
from .data.market_data_provider import MarketDataProvider
from .data.preprocessor import DataPreprocessor
from .features.feature_engineer import FeatureEngineer
from .models.trainer import ModelTrainer
from .utils.logger import setup_logging

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT5 AI Bot — Mac-Native Training")
    p.add_argument("--symbol",    default="XAUUSD")
    p.add_argument("--tf",        default="H1",           help="Primary timeframe: M15, H1, H4, D1")
    p.add_argument("--bars",      type=int, default=2000, help="Number of bars to use for training")
    p.add_argument("--save-dir",  default="saved_models")
    p.add_argument("--config",    default=None)
    p.add_argument("--synthetic", action="store_true",    help="Use synthetic data (offline test)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(Path(args.config) if args.config else None)
    setup_logging(
        level  = str(cfg.logging.get("level", "INFO")),
        log_dir= str(cfg.logging.get("log_dir", "logs")),
    )

    log.info("=" * 60)
    log.info("MT5 AI Bot — Mac Training Pipeline")
    log.info("Symbol: %s | TF: %s | Bars: %d", args.symbol, args.tf, args.bars)
    log.info("=" * 60)

    # ── 1. Market data ────────────────────────────────────────────────────────
    twelve_key = str(cfg.data_provider.get("twelve_data_key", ""))
    provider   = MarketDataProvider(cfg, twelve_data_key=twelve_key)

    if args.synthetic:
        log.info("Using synthetic data (--synthetic flag set).")
        df_primary = provider.generate_synthetic(args.symbol, args.tf, args.bars)
    else:
        log.info("Fetching market data from yfinance …")
        df_primary = provider.get_rates(args.symbol, args.tf, args.bars)
        if df_primary is None or df_primary.empty:
            log.warning("yfinance returned no data — falling back to synthetic.")
            df_primary = provider.generate_synthetic(args.symbol, args.tf, args.bars)

    log.info("Primary data shape: %s  (%s → %s)",
             df_primary.shape, df_primary.index[0], df_primary.index[-1])

    # ── 2. Multi-TF context data ──────────────────────────────────────────────
    context_tfs  = [t for t in cfg.features.as_dict().get("feature_tfs", ["H1", "H4"])
                    if t != args.tf]
    extra_dfs    = {}
    for tf in context_tfs:
        try:
            df_ctx = provider.get_rates(args.symbol, tf, args.bars // 2)
            if df_ctx is not None and not df_ctx.empty:
                extra_dfs[tf] = df_ctx
        except Exception as exc:
            log.warning("Could not fetch context TF %s: %s", tf, exc)

    # ── 3. Feature engineering ────────────────────────────────────────────────
    feat_eng = FeatureEngineer(cfg, extra_dfs=extra_dfs)
    feat_df  = feat_eng.build(df_primary)
    log.info("Feature matrix: %d bars × %d features", *feat_df.shape)

    # ── 4. Preprocessing ─────────────────────────────────────────────────────
    preproc = DataPreprocessor(cfg)

    # Sequential data (LSTM / Transformer)
    (X_seq_tr, y_seq_tr), (X_seq_val, y_seq_val), (X_seq_te, y_seq_te), feat_names = \
        preproc.prepare(feat_df)

    # Flat data (GBM)
    (X_fl_tr, y_fl_tr), (X_fl_val, y_fl_val), (X_fl_te, y_fl_te), _ = \
        preproc.prepare_flat(feat_df)

    log.info(
        "Splits — seq train: %d | val: %d | test: %d",
        len(X_seq_tr), len(X_seq_val), len(X_seq_te),
    )

    # ── 5. Train all models ───────────────────────────────────────────────────
    trainer = ModelTrainer(cfg, save_dir=Path(args.save_dir))
    metrics = trainer.train_all(
        X_seq_tr,  y_seq_tr,
        X_seq_val, y_seq_val,
        X_seq_te,  y_seq_te,
        X_fl_tr,   y_fl_tr,
        X_fl_val,  y_fl_val,
        X_fl_te,   y_fl_te,
        feature_names=feat_names,
    )

    log.info("Training complete!")
    log.info("─" * 40)
    for model, m in metrics.items():
        log.info("%-15s  acc=%.3f  f1=%.3f  auc=%.3f",
                 model, m.get("accuracy", 0), m.get("f1", 0), m.get("roc_auc", 0))
    log.info("─" * 40)
    log.info("Models saved to: %s/", args.save_dir)
    log.info("Next step:  python -m mt5_bot.main_mac --symbol %s --broker paper", args.symbol)


if __name__ == "__main__":
    main()
