"""Configures structured logging with file rotation and optional JSON output."""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any


def setup_logging(
    level:       str  = "INFO",
    log_dir:     str  = "logs",
    rotation:    str  = "daily",
    retention:   int  = 90,
    json_output: bool = False,
) -> None:
    """
    Configure root logger with:
    - Console handler (coloured if supported)
    - Rotating file handler (daily or by size)
    """
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Remove existing handlers
    root.handlers.clear()

    fmt_str = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
    formatter = logging.Formatter(fmt_str, datefmt="%Y-%m-%d %H:%M:%S")

    # ── Console handler ──────────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # ── File handler (TimedRotatingFileHandler) ───────────────────────────────
    log_file = log_dir_path / "mt5_bot.log"
    when = "midnight" if rotation == "daily" else "h"
    file_handler = logging.handlers.TimedRotatingFileHandler(
        log_file, when=when, backupCount=retention, encoding="utf-8"
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # ── Trade log (separate file) ─────────────────────────────────────────────
    trade_logger = logging.getLogger("trades")
    trade_file   = log_dir_path / "trade_events.log"
    trade_handler = logging.handlers.TimedRotatingFileHandler(
        trade_file, when="midnight", backupCount=retention, encoding="utf-8"
    )
    trade_handler.setFormatter(formatter)
    trade_logger.addHandler(trade_handler)
    trade_logger.propagate = False

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    log = logging.getLogger(__name__)
    log.info("Logging initialised → %s  level=%s", log_file, level)
