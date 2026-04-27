# ============================================================
# MODULE: metrics.py
# PURPOSE: Build normalized JSON schemas and performance reports
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import get_logger, save_metrics, utc_now

logger = get_logger(__name__)


# ============================================================
# SCHEMA BUILDERS — one per experiment (M1, M2, M3)
# ============================================================

def build_translation_schema(
    lang: str,
    model_name: str,
    rows_translated: int,
    timing_log: dict,
    exp_dir: Path,
) -> dict:
    """Build and persist the M1/M2 translation experiment schema.

    Args:
        lang:             Language translated — 'French' or 'Spanish'.
        model_name:       HuggingFace model identifier used.
        rows_translated:  Number of rows processed.
        timing_log:       TIMING_LOG snapshot from get_timing_log().
        exp_dir:          Experiment output directory.

    Returns:
        Schema dictionary persisted as metrics.json.
    """
    schema = {
        "experiment_id": f"M{'1' if lang == 'French' else '2'}_translation_{lang.lower()}",
        "timestamp_utc": utc_now(),
        "task": "translation",
        "source_language": lang,
        "target_language": "English",
        "model": {
            "name": model_name,
            "card_url": f"https://huggingface.co/{model_name}",
            "architecture": "MarianMT",
        },
        "performance": {
            "timing_log": timing_log,
            "rows_translated": rows_translated,
            "throughput_rows_per_sec": (
                rows_translated / timing_log.get("translate_batch", 1)
            ),
        },
        "artifacts": {
            "metrics_json": str(exp_dir / "metrics.json"),
        },
    }
    save_metrics(schema, exp_dir / "metrics.json")
    logger.info(f"Translation schema saved — {exp_dir}")
    return schema


def build_sentiment_schema(
    df: pd.DataFrame,
    model_name: str,
    timing_log: dict,
    exp_dir: Path,
) -> dict:
    """Build and persist the M3 sentiment experiment schema.

    Args:
        df:          Annotated DataFrame with Sentiment and Sentiment_Score.
        model_name:  HuggingFace model identifier used.
        timing_log:  TIMING_LOG snapshot from get_timing_log().
        exp_dir:     Experiment output directory.

    Returns:
        Schema dictionary persisted as metrics.json.
    """
    dist = df["Sentiment"].value_counts().to_dict()
    score_stats = df["Sentiment_Score"].describe().to_dict()

    schema = {
        "experiment_id": "M3_sentiment_distilbert",
        "timestamp_utc": utc_now(),
        "task": "sentiment-analysis",
        "model": {
            "name": model_name,
            "card_url": f"https://huggingface.co/{model_name}",
            "architecture": "DistilBERT",
            "fine_tuned_on": "SST-2 (Stanford Sentiment Treebank)",
            "output_labels": ["POSITIVE", "NEGATIVE"],
        },
        "results": {
            "total_rows": len(df),
            "sentiment_distribution": dist,
            "confidence_stats": {
                "mean": round(score_stats["mean"], 4),
                "median": round(score_stats["50%"], 4),
                "std": round(score_stats["std"], 4),
                "min": round(score_stats["min"], 4),
                "max": round(score_stats["max"], 4),
            },
        },
        "performance": {
            "timing_log": timing_log,
            "throughput_rows_per_sec": (
                len(df) / timing_log.get("sentiment_batch", 1)
            ),
        },
        "artifacts": {
            "metrics_json": str(exp_dir / "metrics.json"),
        },
    }
    save_metrics(schema, exp_dir / "metrics.json")
    logger.info(f"Sentiment schema saved — {exp_dir}")
    return schema


# ============================================================
# PERFORMANCE REPORTS — executed visibly in notebook cell 13
# ============================================================

def timing_report(schema: dict) -> pd.DataFrame:
    """Build a human-readable timing report DataFrame from a schema.

    Satisfies RUB-4 — computational performance reporting.

    Args:
        schema: Any experiment schema containing a 'performance' key.

    Returns:
        DataFrame with columns: Stage, Seconds, Rows, Throughput.
    """
    perf = schema.get("performance", {})
    timing_log = perf.get("timing_log", {})
    total_records = perf.get("total_records", 0)

    rows = []
    for stage, seconds in timing_log.items():
        throughput = round(total_records / seconds, 2) if seconds > 0 else 0.0
        rows.append({
            "Stage": stage,
            "Seconds": round(seconds, 3),
            "Records": total_records,
            "Throughput (rec/s)": throughput,
        })

    df = pd.DataFrame(rows)
    logger.info(f"Timing report built — {len(df)} stages")
    return df


def confidence_report(schema: dict) -> pd.DataFrame:
    """Build a confidence statistics report from a sentiment schema.

    Satisfies RUB-4 — model confidence as performance proxy
    when ground truth labels are unavailable.

    Args:
        schema: Sentiment experiment schema with 'results.confidence_stats'.

    Returns:
        DataFrame with one row per statistic.
    """
    stats = schema.get("results", {}).get("confidence_stats", {})
    rows = [
        {"Statistic": k.capitalize(), "Value": round(v, 4)}
        for k, v in stats.items()
    ]
    df = pd.DataFrame(rows)
    logger.info("Confidence report built")
    return df
