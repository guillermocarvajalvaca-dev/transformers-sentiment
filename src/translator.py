# ============================================================
# MODULE: translator.py
# PURPOSE: MarianMT inference for FR->EN and ES->EN translation
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.1.0 — bypass pipeline() registry (removed in transformers 5.x)
#                  use MarianMTModel + MarianTokenizer directly
# ============================================================
from __future__ import annotations

from functools import lru_cache

import torch
import pandas as pd
from transformers import MarianMTModel, MarianTokenizer

from src.config import (
    DEVICE,
    MODEL_ES_EN,
    MODEL_FR_EN,
    TRANSLATABLE_COLUMNS,
    TRUNCATE_LONG,
)
from src.utils import get_logger, timer

logger = get_logger(__name__)


@lru_cache(maxsize=4)
def load_translator(model_name: str) -> tuple:
    """Load and cache MarianMT tokenizer + model for a given model_name.

    Cached to avoid re-downloading or re-initializing on repeated calls.
    Returns (tokenizer, model) tuple — both moved to DEVICE.
    """
    logger.info(f"Loading translation model: {model_name}")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(DEVICE)  # type: ignore[call-overload]
    logger.info(f"Model loaded on {DEVICE}: {model_name}")
    return tokenizer, model


@timer("translate_batch")
def translate_texts(texts: list[str], src_lang: str) -> list[str]:
    """Translate a list of texts from src_lang to English.

    Args:
        texts:    List of source-language strings.
        src_lang: 'fr' for French or 'es' for Spanish.

    Returns:
        List of translated English strings in the same order as input.

    Note:
        truncation=True (TRUNCATE_LONG) prevents errors on texts > 512 tokens (B7).
        Uses MarianMT directly — pipeline("translation") removed in transformers 5.x.
    """
    model_name = MODEL_FR_EN if src_lang == "fr" else MODEL_ES_EN
    tokenizer, model = load_translator(model_name)

    # Tokenize with padding + truncation to handle variable-length inputs
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=TRUNCATE_LONG,
        max_length=512,
    )
    # Move input tensors to the same device as the model
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        translated_tokens = model.generate(**inputs)

    return [
        tokenizer.decode(t, skip_special_tokens=True)
        for t in translated_tokens
    ]


def translate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Translate TRANSLATABLE_COLUMNS for French and Spanish rows to English.

    English rows pass through unchanged (RUB-7).
    Preserves Original_Synopsis and Original_Review columns for evidence (Celda 7).
    """
    df = df.copy()

    # Preserve originals for before/after evidence display in Celda 7
    # These auxiliary columns are stripped by enforce_output_schema before export
    for col in TRANSLATABLE_COLUMNS:
        df[f"Original_{col}"] = df[col]

    for lang_code, lang_name in [("fr", "French"), ("es", "Spanish")]:
        mask = df["Original_Language"] == lang_name
        if not mask.any():
            logger.warning(f"No rows found for language: {lang_name}")
            continue

        for col in TRANSLATABLE_COLUMNS:  # iterates both Synopsis AND Review (RUB-2)
            originals = df.loc[mask, col].tolist()
            translated = translate_texts(originals, src_lang=lang_code)
            df.loc[mask, col] = translated
            logger.info(
                f"Translated {len(originals)} '{col}' rows from {lang_name}"
            )

    # English rows: no modification applied (RUB-7 — bypass translator entirely)
    return df