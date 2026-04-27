# ============================================================
# MODULE: utils.py
# PURPOSE: Shared utilities — logging, timing, seeding, I/O
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

# === GLOBAL TIMING LOG — written by @timer, read by notebook cells (B1) ===
# Lives here so all decorated functions share the same dict instance.
# If this lived in the notebook, decorators in src/ would write to a different object.
TIMING_LOG: dict[str, float] = {}


def reset_timing_log() -> None:
    """Clear TIMING_LOG. Call once at the top of each notebook run."""
    TIMING_LOG.clear()


def get_timing_log() -> dict[str, float]:
    """Return a copy of TIMING_LOG for injection into JSON schemas."""
    return dict(TIMING_LOG)


def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with a single StreamHandler (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(name)s] %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def timer(label: str) -> Callable:
    """Decorator that accumulates elapsed time into the global TIMING_LOG.

    Usage:
        @timer("translate_batch")
        def translate_texts(...): ...

    After execution, TIMING_LOG["translate_batch"] holds total seconds.
    """
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            # Accumulate — function may be called multiple times per run
            TIMING_LOG[label] = TIMING_LOG.get(label, 0.0) + elapsed
            get_logger("timer").info(f"{label}: {elapsed:.3f}s")
            return result
        return wrapper
    return decorator


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they do not exist (parents included)."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_metrics(metrics: dict[str, Any], out_path: Path) -> Path:
    """Persist a metrics dict as JSON to out_path.

    Args:
        metrics:  Dictionary of metric key-value pairs.
        out_path: Full path including filename (e.g. experiments/M1/metrics.json).

    Returns:
        Resolved path to the written file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
    get_logger("utils").info(f"Metrics saved to {out_path}")
    return out_path


def load_metrics(path: Path) -> dict[str, Any]:
    """Load a JSON metrics file from disk.

    Args:
        path: Full path to the metrics.json file.

    Returns:
        Parsed dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
