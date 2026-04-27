# ============================================================
# MODULE: test_pipeline.py
# PURPOSE: Unit tests for src/ modules — Capa 6 Quality Gate
#          Tests are fast, deterministic, and model-free.
#          HuggingFace models are mocked — no downloads required.
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# ============================================================
# FIXTURES — reusable test data
# ============================================================

@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Minimal valid 30-row DataFrame matching pipeline schema."""
    rows = []
    for i in range(10):
        rows.append({
            "Title": f"Movie EN {i}",
            "Year": 2020 + i,
            "Synopsis": f"Synopsis EN {i}",
            "Review": f"Review EN {i}",
            "Original_Language": "English",
        })
    for i in range(10):
        rows.append({
            "Title": f"Film FR {i}",
            "Year": 2020 + i,
            "Synopsis": f"Sinopsis FR {i}",
            "Review": f"Critique FR {i}",
            "Original_Language": "French",
        })
    for i in range(10):
        rows.append({
            "Title": f"Pelicula ES {i}",
            "Year": 2020 + i,
            "Synopsis": f"Sinopsis ES {i}",
            "Review": f"Critica ES {i}",
            "Original_Language": "Spanish",
        })
    return pd.DataFrame(rows)


@pytest.fixture
def annotated_df(valid_df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame with Sentiment and Sentiment_Score columns added."""
    df = valid_df.copy()
    df["Sentiment"] = ["POSITIVE"] * 15 + ["NEGATIVE"] * 15
    df["Sentiment_Score"] = [0.95] * 15 + [0.88] * 15
    return df


# ============================================================
# TESTS — config.py
# ============================================================

class TestConfig:
    """Validate configuration constants meet rubric requirements."""

    def test_output_columns_count(self) -> None:
        """RUB-6: exactly 6 output columns defined."""
        from src.config import OUTPUT_COLUMNS
        assert len(OUTPUT_COLUMNS) == 6, (
            f"Expected 6 OUTPUT_COLUMNS, got {len(OUTPUT_COLUMNS)}"
        )

    def test_output_columns_names(self) -> None:
        """RUB-6: column names match rubric specification exactly."""
        from src.config import OUTPUT_COLUMNS
        expected = ["Title", "Year", "Synopsis", "Review",
                    "Original_Language", "Sentiment"]
        assert OUTPUT_COLUMNS == expected, (
            f"Column mismatch: {OUTPUT_COLUMNS}"
        )

    def test_translatable_columns(self) -> None:
        """RUB-2: both Synopsis and Review must be translated."""
        from src.config import TRANSLATABLE_COLUMNS
        assert "Synopsis" in TRANSLATABLE_COLUMNS
        assert "Review" in TRANSLATABLE_COLUMNS

    def test_csv_specs_languages(self) -> None:
        """Three languages must be configured: English, French, Spanish."""
        from src.config import CSV_SPECS
        languages = {spec["language"] for spec in CSV_SPECS.values()}
        assert languages == {"English", "French", "Spanish"}

    def test_models_cache_dir_created(self) -> None:
        """HF_HOME must point to project-local models_cache/ (B2)."""
        import os
        from src.config import MODELS_CACHE_DIR
        assert MODELS_CACHE_DIR.exists(), "models_cache/ was not created"
        assert os.environ.get("HF_HOME") == str(MODELS_CACHE_DIR)


# ============================================================
# TESTS — utils.py
# ============================================================

class TestUtils:
    """Validate timing log and seed utilities."""

    def test_timing_log_reset(self) -> None:
        """reset_timing_log() must clear the global TIMING_LOG."""
        from src.utils import TIMING_LOG, reset_timing_log
        TIMING_LOG["test_stage"] = 1.23
        reset_timing_log()
        assert TIMING_LOG == {}, "TIMING_LOG not cleared after reset"

    def test_timing_log_get_returns_copy(self) -> None:
        """get_timing_log() must return a copy, not the original dict."""
        from src.utils import TIMING_LOG, get_timing_log, reset_timing_log
        reset_timing_log()
        TIMING_LOG["stage_a"] = 0.5
        snapshot = get_timing_log()
        snapshot["stage_b"] = 9.9  # mutate the copy
        assert "stage_b" not in TIMING_LOG, (
            "get_timing_log() returned reference, not copy"
        )

    def test_set_seed_reproducibility(self) -> None:
        """set_seed() must produce reproducible random outputs."""
        import random
        from src.utils import set_seed
        set_seed(42)
        val1 = random.random()
        set_seed(42)
        val2 = random.random()
        assert val1 == val2, "set_seed() did not produce reproducible results"

    def test_ensure_dirs(self, tmp_path: Path) -> None:
        """ensure_dirs() must create nested directories."""
        from src.utils import ensure_dirs
        target = tmp_path / "a" / "b" / "c"
        ensure_dirs(target)
        assert target.exists(), f"Directory not created: {target}"


# ============================================================
# TESTS — data.py
# ============================================================

class TestData:
    """Validate schema validation logic."""

    def test_validate_schema_passes(self, valid_df: pd.DataFrame) -> None:
        """validate_schema() must return True for a valid 30-row DataFrame."""
        from src.data import validate_schema
        assert validate_schema(valid_df) is True

    def test_validate_schema_wrong_row_count(self, valid_df: pd.DataFrame) -> None:
        """validate_schema() must raise AssertionError if rows != 30."""
        from src.data import validate_schema
        with pytest.raises(AssertionError, match="Expected 30 rows"):
            validate_schema(valid_df.head(25))

    def test_validate_schema_missing_column(self, valid_df: pd.DataFrame) -> None:
        """validate_schema() must raise AssertionError for missing columns."""
        from src.data import validate_schema
        df_broken = valid_df.drop(columns=["Synopsis"])
        with pytest.raises(AssertionError, match="Missing columns"):
            validate_schema(df_broken)

    def test_validate_schema_invalid_language(self, valid_df: pd.DataFrame) -> None:
        """validate_schema() must raise AssertionError for unexpected language."""
        from src.data import validate_schema
        df_broken = valid_df.copy()
        df_broken.loc[0, "Original_Language"] = "German"
        with pytest.raises(AssertionError):
            validate_schema(df_broken)


# ============================================================
# TESTS — exporter.py
# ============================================================

class TestExporter:
    """Validate schema enforcement before export."""

    def test_enforce_output_schema_strips_auxiliary(
        self, annotated_df: pd.DataFrame
    ) -> None:
        """enforce_output_schema() must strip Sentiment_Score from output."""
        from src.exporter import enforce_output_schema
        from src.config import OUTPUT_COLUMNS
        df_clean = enforce_output_schema(annotated_df)
        assert list(df_clean.columns) == OUTPUT_COLUMNS
        assert "Sentiment_Score" not in df_clean.columns

    def test_enforce_output_schema_raises_on_missing(
        self, annotated_df: pd.DataFrame
    ) -> None:
        """enforce_output_schema() must raise ValueError if mandatory column missing."""
        from src.exporter import enforce_output_schema
        df_broken = annotated_df.drop(columns=["Sentiment"])
        with pytest.raises(ValueError, match="Mandatory columns missing"):
            enforce_output_schema(df_broken)

    def test_export_csv_creates_file(
        self, annotated_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """export_csv() must write a readable CSV with exactly 6 columns."""
        from src.exporter import export_csv
        from src.config import OUTPUT_COLUMNS
        out = tmp_path / "test_output.csv"
        export_csv(annotated_df, path=out)
        assert out.exists()
        df_read = pd.read_csv(out)
        assert len(df_read) == 30
        assert df_read.columns.tolist() == OUTPUT_COLUMNS

    def test_export_sqlite_creates_db(
        self, annotated_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """export_sqlite() must write a queryable SQLite database."""
        import sqlite3
        from src.exporter import export_sqlite
        out = tmp_path / "test.db"
        export_sqlite(annotated_df, path=out, table="reviews")
        assert out.exists()
        with sqlite3.connect(out) as conn:
            count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        assert count == 30


# ============================================================
# TESTS — metrics.py
# ============================================================

class TestMetrics:
    """Validate report builders with mock data."""

    def test_timing_report_structure(self) -> None:
        """timing_report() must return a DataFrame with expected columns."""
        from src.metrics import timing_report
        schema = {
            "performance": {
                "timing_log": {"translate_batch": 2.5, "sentiment_batch": 0.8},
                "total_records": 30,
            }
        }
        df = timing_report(schema)
        assert isinstance(df, pd.DataFrame)
        assert "Stage" in df.columns
        assert "Seconds" in df.columns
        assert len(df) == 2

    def test_confidence_report_structure(self) -> None:
        """confidence_report() must return a DataFrame with Statistic and Value."""
        from src.metrics import confidence_report
        schema = {
            "results": {
                "confidence_stats": {
                    "mean": 0.95, "median": 0.97,
                    "std": 0.03, "min": 0.81, "max": 0.99,
                }
            }
        }
        df = confidence_report(schema)
        assert isinstance(df, pd.DataFrame)
        assert "Statistic" in df.columns
        assert "Value" in df.columns
        assert len(df) == 5


# ============================================================
# TESTS — translator.py (mocked — no model download)
# ============================================================

class TestTranslator:
    """Validate translation logic with mocked HuggingFace pipeline."""

    def test_translate_dataframe_preserves_english(
        self, valid_df: pd.DataFrame
    ) -> None:
        """English rows must pass through translate_dataframe() unchanged (RUB-7)."""
        from src.translator import translate_dataframe

        # Mock the pipeline so no model is downloaded
        mock_pipe = MagicMock(return_value=[
            {"translation_text": "translated"} for _ in range(10)
        ])
        with patch("src.translator.load_translator", return_value=mock_pipe):
            df_translated = translate_dataframe(valid_df)

        english_original = valid_df[valid_df["Original_Language"] == "English"]
        english_translated = df_translated[
            df_translated["Original_Language"] == "English"
        ]
        # Synopsis and Review must be identical for English rows
        pd.testing.assert_series_equal(
            english_original["Synopsis"].reset_index(drop=True),
            english_translated["Synopsis"].reset_index(drop=True),
        )

    def test_translate_dataframe_adds_original_columns(
        self, valid_df: pd.DataFrame
    ) -> None:
        """translate_dataframe() must add Original_Synopsis and Original_Review."""
        from src.translator import translate_dataframe

        mock_pipe = MagicMock(return_value=[
            {"translation_text": "translated"} for _ in range(10)
        ])
        with patch("src.translator.load_translator", return_value=mock_pipe):
            df_translated = translate_dataframe(valid_df)

        assert "Original_Synopsis" in df_translated.columns
        assert "Original_Review" in df_translated.columns


# ============================================================
# TESTS — sentiment.py (mocked — no model download)
# ============================================================

class TestSentiment:
    """Validate sentiment annotation with mocked DistilBERT."""

    def test_annotate_dataframe_adds_columns(
        self, valid_df: pd.DataFrame
    ) -> None:
        """annotate_dataframe() must add Sentiment and Sentiment_Score columns."""
        from src.sentiment import annotate_dataframe

        mock_results = [
            {"label": "POSITIVE", "score": 0.95}
            for _ in range(len(valid_df))
        ]
        with patch("src.sentiment.classify_sentiments", return_value=mock_results):
            df_annotated = annotate_dataframe(valid_df)

        assert "Sentiment" in df_annotated.columns
        assert "Sentiment_Score" in df_annotated.columns

    def test_annotate_dataframe_binary_labels(
        self, valid_df: pd.DataFrame
    ) -> None:
        """annotate_dataframe() must produce only POSITIVE or NEGATIVE labels (RUB-3)."""
        from src.sentiment import annotate_dataframe

        mock_results = [
            {"label": "POSITIVE" if i % 2 == 0 else "NEGATIVE", "score": 0.9}
            for i in range(len(valid_df))
        ]
        with patch("src.sentiment.classify_sentiments", return_value=mock_results):
            df_annotated = annotate_dataframe(valid_df)

        unique_labels = set(df_annotated["Sentiment"].unique())
        assert unique_labels.issubset({"POSITIVE", "NEGATIVE"}), (
            f"Unexpected labels: {unique_labels - {'POSITIVE', 'NEGATIVE'}}"
        )