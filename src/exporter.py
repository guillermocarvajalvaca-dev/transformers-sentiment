# ============================================================
# MODULE: exporter.py
# PURPOSE: Export final DataFrame to CSV and SQLite with schema enforcement
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.0.0
# ============================================================
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.config import (
    OUTPUT_COLUMNS,
    OUTPUT_CSV,
    OUTPUT_SQLITE,
    OUTPUT_TABLE,
)
from src.utils import get_logger

logger = get_logger(__name__)


def enforce_output_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee exactly the 6 columns required by RUB-6 before any export.

    Strips auxiliary columns such as Sentiment_Score, Original_Synopsis,
    and Original_Review that are used internally but must not appear in
    the deliverable CSV or SQLite table.

    Args:
        df: Annotated DataFrame containing all pipeline columns.

    Returns:
        DataFrame with exactly the 6 OUTPUT_COLUMNS in order.

    Raises:
        ValueError: If any mandatory output column is missing.
    """
    missing = [c for c in OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Mandatory columns missing before export: {missing}")

    df_clean = df[OUTPUT_COLUMNS].copy()

    extra = set(df.columns) - set(OUTPUT_COLUMNS)
    if extra:
        logger.info(f"Auxiliary columns excluded from export: {sorted(extra)}")

    return df_clean


def export_csv(df: pd.DataFrame, path: Path = OUTPUT_CSV) -> Path:
    """Write the final DataFrame to CSV after schema enforcement.

    Args:
        df:   Annotated DataFrame (may contain auxiliary columns).
        path: Destination path for the CSV file.

    Returns:
        Resolved path to the written CSV file.
    """
    df_clean = enforce_output_schema(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(path, index=False, encoding="utf-8")
    logger.info(
        f"CSV written — {len(df_clean)} rows x {len(df_clean.columns)} cols — {path}"
    )
    return path


def export_sqlite(
    df: pd.DataFrame,
    path: Path = OUTPUT_SQLITE,
    table: str = OUTPUT_TABLE,
) -> Path:
    """Write the final DataFrame to a SQLite database after schema enforcement.

    Args:
        df:    Annotated DataFrame (may contain auxiliary columns).
        path:  Destination path for the SQLite file.
        table: Table name inside the database.

    Returns:
        Resolved path to the written SQLite file.
    """
    df_clean = enforce_output_schema(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        df_clean.to_sql(table, conn, if_exists="replace", index=False)
    logger.info(f"SQLite written — table='{table}' — {path}")
    return path


def verify_outputs(
    csv_path: Path = OUTPUT_CSV,
    db_path: Path = OUTPUT_SQLITE,
    table: str = OUTPUT_TABLE,
) -> dict:
    """Read both output artifacts and return a verification summary.

    Used in notebook cell 9 to assert integrity of exported files.

    Args:
        csv_path: Path to the CSV deliverable.
        db_path:  Path to the SQLite database.
        table:    Table name to query inside the database.

    Returns:
        Dictionary with row counts, column lists, and match flags.
    """
    summary: dict = {}

    # --- CSV verification ---
    df_csv = pd.read_csv(csv_path, encoding="utf-8")
    summary["csv_rows"] = len(df_csv)
    summary["csv_columns"] = df_csv.columns.tolist()
    summary["csv_columns_match"] = (df_csv.columns.tolist() == OUTPUT_COLUMNS)

    # --- SQLite verification ---
    with sqlite3.connect(db_path) as conn:
        df_db = pd.read_sql_query(f"SELECT * FROM {table}", conn)  # nosec B608 ? table is a config constant, not user input
    summary["sqlite_rows"] = len(df_db)
    summary["sqlite_columns"] = df_db.columns.tolist()
    summary["sqlite_match_csv"] = (len(df_db) == len(df_csv))

    return summary
