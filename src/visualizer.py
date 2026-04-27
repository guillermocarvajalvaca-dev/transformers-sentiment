# ============================================================
# MODULE: visualizer.py
# PURPOSE: Generate BI plots with semantic palette and storytelling titles
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    CONF_HIGH_THRESHOLD,
    CONF_LOW_THRESHOLD,
    PALETTE,
    PLOT_DPI,
    PLOT_FIGSIZE_SQUARE,
    PLOT_FIGSIZE_WIDE,
)
from src.utils import get_logger

logger = get_logger(__name__)


def _setup_style() -> None:
    """Apply plot style with fallback for older seaborn versions (B4).

    'seaborn-v0_8-whitegrid' raises ValueError in seaborn < 0.12.
    Fallback uses sns.set_theme() which is version-agnostic.
    """
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except (OSError, ValueError):
        sns.set_theme(style="whitegrid")

    plt.rcParams.update({
        "figure.facecolor": PALETTE["background"],
        "axes.facecolor":   PALETTE["background"],
        "grid.color":       PALETTE["grid"],
    })


def _save(fig: plt.Figure, out_path: Path) -> Path:
    """Save figure and assert the file was written successfully (B5).

    Args:
        fig:      Matplotlib figure to save.
        out_path: Full destination path including filename.

    Returns:
        Resolved path to the saved PNG file.

    Raises:
        AssertionError: If the file was not written or has zero bytes.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    assert out_path.exists() and out_path.stat().st_size > 0, (
        f"Plot file was not written: {out_path}"
    )
    logger.info(f"Plot saved — {out_path}")
    return out_path


def plot_sentiment_distribution(df: pd.DataFrame, exp_dir: Path) -> Path:
    """Bar chart: overall POSITIVE vs NEGATIVE distribution.

    Storytelling-first title states the conclusion, not the description.

    Args:
        df:      Annotated DataFrame with Sentiment column.
        exp_dir: Directory where the PNG will be saved.

    Returns:
        Path to the saved PNG file.
    """
    _setup_style()
    counts = df["Sentiment"].value_counts()
    pos = int(counts.get("POSITIVE", 0))
    neg = int(counts.get("NEGATIVE", 0))
    total = pos + neg
    pct_pos = 100.0 * pos / max(total, 1)

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    bars = ax.barh(
        ["POSITIVE", "NEGATIVE"],
        [pos, neg],
        color=[PALETTE["POSITIVE"], PALETTE["NEGATIVE"]],
    )
    ax.set_title(
        f"{pct_pos:.0f}% of reviewed films express positive sentiment",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Number of reviews")
    for bar, val in zip(bars, [pos, neg]):
        ax.text(
            val + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({100.0 * val / max(total, 1):.0f}%)",
            va="center", fontsize=11,
        )
    return _save(fig, exp_dir / "sentiment_distribution.png")


def plot_sentiment_by_language(df: pd.DataFrame, exp_dir: Path) -> Path:
    """Grouped bar chart: sentiment breakdown per original language.

    Args:
        df:      Annotated DataFrame with Sentiment and Original_Language.
        exp_dir: Directory where the PNG will be saved.

    Returns:
        Path to the saved PNG file.
    """
    _setup_style()
    pivot = (
        df.groupby(["Original_Language", "Sentiment"])
        .size()
        .unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    pivot.plot(
        kind="bar",
        ax=ax,
        color=[PALETTE.get(c, "#888888") for c in pivot.columns],
        edgecolor="white",
        width=0.6,
    )
    ax.set_title(
        "Sentiment varies across source languages",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Original Language")
    ax.set_ylabel("Number of reviews")
    ax.legend(title="Sentiment")
    plt.xticks(rotation=0)
    return _save(fig, exp_dir / "sentiment_by_language.png")


def plot_confidence_histogram(df: pd.DataFrame, exp_dir: Path) -> Path:
    """Histogram: distribution of model confidence scores.

    Args:
        df:      Annotated DataFrame with Sentiment_Score column.
        exp_dir: Directory where the PNG will be saved.

    Returns:
        Path to the saved PNG file.
    """
    _setup_style()
    mean_score = df["Sentiment_Score"].mean()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_SQUARE)
    ax.hist(
        df["Sentiment_Score"],
        bins=10,
        color=PALETTE["POSITIVE"],
        edgecolor="white",
        alpha=0.85,
    )
    ax.axvline(mean_score, color=PALETTE["NEGATIVE"], linestyle="--", linewidth=1.5,
               label=f"Mean: {mean_score:.3f}")
    ax.set_title(
        f"Model confidence averages {mean_score:.2f} — high certainty overall",
        fontsize=13, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Confidence score")
    ax.set_ylabel("Count")
    ax.legend()
    return _save(fig, exp_dir / "confidence_histogram.png")


def plot_confidence_by_sentiment(df: pd.DataFrame, exp_dir: Path) -> Path:
    """Scatter plot: confidence score per review colored by sentiment.

    Args:
        df:      Annotated DataFrame with Sentiment and Sentiment_Score.
        exp_dir: Directory where the PNG will be saved.

    Returns:
        Path to the saved PNG file.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    for label in ["POSITIVE", "NEGATIVE"]:
        subset = df[df["Sentiment"] == label]
        ax.scatter(
            range(len(subset)),
            subset["Sentiment_Score"],
            color=PALETTE[label],
            label=label,
            alpha=0.8,
            s=60,
        )
    ax.axhline(CONF_HIGH_THRESHOLD, color=PALETTE["high_conf"],
               linestyle="--", linewidth=1, label=f"High conf ({CONF_HIGH_THRESHOLD})")
    ax.axhline(CONF_LOW_THRESHOLD, color=PALETTE["low_conf"],
               linestyle=":", linewidth=1, label=f"Low conf ({CONF_LOW_THRESHOLD})")
    ax.set_title(
        "Most predictions land above 0.90 confidence threshold",
        fontsize=13, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Review index")
    ax.set_ylabel("Confidence score")
    ax.legend()
    return _save(fig, exp_dir / "confidence_scatter.png")


def plot_language_distribution(df: pd.DataFrame, exp_dir: Path) -> Path:
    """Horizontal bar chart: review count per original language.

    Args:
        df:      Annotated DataFrame with Original_Language column.
        exp_dir: Directory where the PNG will be saved.

    Returns:
        Path to the saved PNG file.
    """
    _setup_style()
    counts = df["Original_Language"].value_counts()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_SQUARE)
    bars = ax.barh(
        counts.index.tolist(),
        counts.values.tolist(),
        color=[PALETTE.get(lang, "#888888") for lang in counts.index],
    )
    ax.set_title(
        "Dataset balanced — 10 reviews per language",
        fontsize=13, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Number of reviews")
    for bar, val in zip(bars, counts.values):
        ax.text(
            val + 0.1,
            bar.get_y() + bar.get_height() / 2,
            str(val), va="center", fontsize=11,
        )
    return _save(fig, exp_dir / "language_distribution.png")


def generate_all_plots(
    df: pd.DataFrame,
    exp_dir: Path,
) -> dict[str, Path]:
    """Orchestrate all 5 BI plots and validate each file was written.

    Args:
        df:      Fully annotated DataFrame.
        exp_dir: Directory where all PNGs will be saved.

    Returns:
        Dictionary mapping plot name to its saved Path.

    Raises:
        AssertionError: If any plot file is missing after generation.
    """
    plots: dict[str, Path] = {
        "sentiment_distribution":  plot_sentiment_distribution(df, exp_dir),
        "sentiment_by_language":   plot_sentiment_by_language(df, exp_dir),
        "confidence_histogram":    plot_confidence_histogram(df, exp_dir),
        "confidence_scatter":      plot_confidence_by_sentiment(df, exp_dir),
        "language_distribution":   plot_language_distribution(df, exp_dir),
    }

    # Final integrity check — all paths must exist (B5)
    for name, path in plots.items():
        assert path.exists(), f"Missing plot after generation: {name}"

    logger.info(f"{len(plots)} plots saved to {exp_dir}")
    return plots
