# ============================================================
# MODULE: sentiment.py
# PURPOSE: Binary sentiment classification using DistilBERT SST-2
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from transformers import pipeline

from src.config import DEVICE, MODEL_SENTIMENT, SENTIMENT_BATCH, TRUNCATE_LONG
from src.utils import get_logger, timer

logger = get_logger(__name__)

# DistilBERT SST-2 native labels: {POSITIVE, NEGATIVE}
# Binary by architecture — the classification head has exactly 2 logits.
# No NEUTRAL class exists. Direct match to RUB-3 requirement.


@lru_cache(maxsize=2)
def load_sentiment_pipeline():
    """Load and cache the DistilBERT SST-2 sentiment pipeline.

    Cached to avoid re-initializing the model on repeated calls
    within the same session.

    Returns:
        HuggingFace pipeline object ready for inference.
    """
    logger.info(f"Loading sentiment model: {MODEL_SENTIMENT}")
    return pipeline(
        "sentiment-analysis",
        model=MODEL_SENTIMENT,
        device=DEVICE,
    )


@timer("sentiment_batch")
def classify_sentiments(texts: list[str]) -> list[dict]:
    """Run sentiment classification on a list of texts.

    Args:
        texts: List of English strings (translated or original).

    Returns:
        List of dicts with keys 'label' (POSITIVE/NEGATIVE) and 'score' (float).
    """
    pipe = load_sentiment_pipeline()
    return pipe(texts, truncation=TRUNCATE_LONG, batch_size=SENTIMENT_BATCH)


def annotate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add Sentiment and Sentiment_Score columns to the DataFrame.

    NOTE on RUB-7: English reviews bypass translator.py entirely and arrive
    here with their original text intact. This function does not distinguish
    by Original_Language — it scores all rows on their (possibly translated)
    Review field.

    NOTE on Sentiment_Score: This auxiliary column supports BI visualizations
    and confidence reporting. It is excluded from the final CSV and SQLite
    export by enforce_output_schema() — only Sentiment (POSITIVE/NEGATIVE)
    appears in the deliverable per RUB-6.

    Args:
        df: DataFrame with Review column in English for all rows.

    Returns:
        DataFrame with two new columns: Sentiment and Sentiment_Score.
    """
    df = df.copy()
    results = classify_sentiments(df["Review"].tolist())
    df["Sentiment"] = [r["label"] for r in results]
    df["Sentiment_Score"] = [r["score"] for r in results]

    # Log distribution for quick sanity check
    dist = df["Sentiment"].value_counts().to_dict()
    logger.info(f"Sentiment distribution: {dist}")

    return df
