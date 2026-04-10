"""
train.py
========
Standalone training script.

Usage
-----
python -m mt5_bot.train --symbol XAUUSD --tf H1 --bars 5000
python -m mt5_bot.train --symbol EURUSD --bars 3000 --save-dir saved_models/eurusd
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config.settings import load_config
from .data.data_collector import MT5DataCollector
from .data.preprocessor import DataPreprocessor
from .features.feature_engineer import FeatureEngineer
from .models.trainer import ModelTrainer
from .utils.logger import setup_logging

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MT5 AI Bot — Training Pipeline")
    p.add_argument("--symbol",   default="XAUUSD",         help="Trading symbol")
    p.add_argument("--tf",       default="H1",             help="Primary timeframe")
    p.add_argument("--bars",     type=int, default=5000,   help="Number of bars to fetch")
    p.add_argument("--config",   default=None,             help="Path to config.yaml")
    p.add_argument("--save-dir", default="saved_models",   help="Directory for saved models")
    p.add_argument("--no-mt5",   action="store_true",      help="Use synthetic data (no MT5 required)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(Path(args.config) if args.config else None)
    setup_logging(
        level=str(cfg.logging.get("level", "INFO")),
        log_dir=str(cfg.logging.get("log_dir", "logs")),
    )

    log.info("=" * 60)
    log.info("MT5 AI Bot — Training Pipeline")
    log.info("Symbol: %s | TF: %s | Bars: %d", args.symbol, args.tf, args.bars)
    log.info("=" * 60)

    # ── 1. Data collection ────────────────────────────────────────────────────
    collector = MT5DataCollector(cfg)
    if not args.no_mt5:
        connected = collector.connect()
        if not connected:
            log.warning("MT5 not available — using synthetic data.")

    tfs = cfg.features.as_dict().get("feature_tfs", ["H1", "H4"])
    multi_tf = collector.get_multi_tf_data(args.symbol, tfs, args.bars)
    df_primary = multi_tf.get(args.tf) or collector.get_rates(args.symbol, args.tf, args.bars)

    if df_primary is None or df_primary.empty:
        log.error("No data available. Exiting.")
        sys.exit(1)

    log.info("Primary data shape: %s", df_primary.shape)

    # ── 2. Feature engineering ────────────────────────────────────────────────
    # Build extra context from higher timeframes
    extra_dfs = {k: v for k, v in multi_tf.items() if k != args.tf}
    feat_eng  = FeatureEngineer(cfg, extra_dfs=extra_dfs)
    feat_df   = feat_eng.build(df_primary)
    log.info("Feature DataFrame shape: %s", feat_df.shape)

    # ── 3. Preprocessing ─────────────────────────────────────────────────────
    preproc = DataPreprocessor(cfg)

    # Sequential splits (for LSTM / Transformer)
    (X_seq_tr, y_seq_tr), (X_seq_val, y_seq_val), (X_seq_te, y_seq_te), feat_names = \
        preproc.prepare(feat_df)

    # Flat splits (for GBM)
    (X_fl_tr, y_fl_tr), (X_fl_val, y_fl_val), (X_fl_te, y_fl_te), _ = \
        preproc.prepare_flat(feat_df)

    # ── 4. Training ───────────────────────────────────────────────────────────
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

    log.info("Training complete.")
    log.info("Ensemble test metrics: %s", metrics.get("ensemble", {}))

    collector.disconnect()


if __name__ == "__main__":
    main()
