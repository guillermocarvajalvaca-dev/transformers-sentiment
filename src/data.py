# ============================================================
# MODULE: data.py
# PURPOSE: Load, normalize and validate the three input CSVs
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CSV_SPECS, DATA_RAW_DIR
from src.utils import get_logger

logger = get_logger(__name__)


def load_single_csv(key: str, raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load one CSV, rename columns to the standard schema, and tag language.

    Args:
        key:     One of 'eng', 'fr', 'sp' — must exist in CSV_SPECS.
        raw_dir: Directory containing the raw CSV files.

    Returns:
        DataFrame with columns: Title, Year, Synopsis, Review, Original_Language.

    Raises:
        FileNotFoundError: If the CSV file does not exist at raw_dir.
        ValueError:        If required columns are missing after rename.
    """
    spec = CSV_SPECS[key]
    path = raw_dir / spec["filename"]

    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    # --- Defensive load — try UTF-8 first, fall back to latin-1 (B3) ---
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
        logger.warning(f"{spec['filename']} loaded with latin-1 fallback")

    # --- Print actual columns BEFORE rename so mismatches are visible (B3) ---
    logger.info(f"{spec['filename']} — raw columns: {df.columns.tolist()}")

    # --- Rename to standard schema ---
    df = df.rename(columns=spec["columns"])

    # --- Validate all required columns are present after rename ---
    required = ["Title", "Year", "Synopsis", "Review"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{spec['filename']}: missing columns after rename: {missing}"
        )

    # --- Tag language for downstream routing ---
    df["Original_Language"] = spec["language"]

    logger.info(
        f"{spec['filename']} loaded — {len(df)} rows | language: {spec['language']}"
    )
    return df


def load_all_reviews(raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load all three CSVs and concatenate into a single 30-row DataFrame.

    Args:
        raw_dir: Directory containing the raw CSV files.

    Returns:
        Concatenated DataFrame with 30 rows and standard schema columns.
    """
    frames = [load_single_csv(key, raw_dir) for key in CSV_SPECS]
    df = pd.concat(frames, ignore_index=True)
    logger.info(f"All CSVs merged — total rows: {len(df)}")
    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate that the unified DataFrame meets the pipeline schema requirements.

    Checks:
        - Row count equals 30
        - All required columns present
        - Original_Language contains only expected values
        - No fully-null rows

    Args:
        df: Unified DataFrame from load_all_reviews().

    Returns:
        True if all checks pass.

    Raises:
        AssertionError: On any schema violation.
    """
    # Row count
    assert len(df) == 30, f"Expected 30 rows, got {len(df)}"

    # Required columns
    required = ["Title", "Year", "Synopsis", "Review", "Original_Language"]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing columns: {missing}"

    # Valid language values
    valid_langs = {"English", "French", "Spanish"}
    actual_langs = set(df["Original_Language"].unique())
    assert actual_langs == valid_langs, (
        f"Unexpected language values: {actual_langs - valid_langs}"
    )

    # No fully-null rows
    null_rows = df[df.isnull().all(axis=1)]
    assert len(null_rows) == 0, f"Found {len(null_rows)} fully-null rows"

    logger.info(
        f"Schema validation passed — {len(df)} rows | "
        f"languages: {sorted(actual_langs)}"
    )
    return True
