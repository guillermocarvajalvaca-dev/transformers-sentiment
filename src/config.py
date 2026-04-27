# ============================================================
# MODULE: config.py
# PURPOSE: Central configuration — paths, model IDs, schema constants, palette
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 3.1.0 — fix CSV_SPECS to match actual docente column names
# ============================================================
from __future__ import annotations
import os
from pathlib import Path
import torch

# --- Environment detection ---
_IN_COLAB: bool = ("COLAB_GPU" in os.environ or os.path.exists("/content"))
if _IN_COLAB:
    BASE_PATH: Path = Path("/content/drive/MyDrive/transformers-sentiment")
else:
    BASE_PATH = Path(__file__).resolve().parent.parent

# --- Derived paths ---
DATA_RAW_DIR        : Path = BASE_PATH / "data" / "raw"
DATA_PROCESSED_DIR  : Path = BASE_PATH / "data" / "processed"
OUTPUTS_DIR         : Path = BASE_PATH / "outputs"
EXPERIMENTS_DIR     : Path = BASE_PATH / "experiments"
MODELS_CACHE_DIR    : Path = BASE_PATH / "models_cache"

# --- Force HuggingFace to use models_cache/ of this project ---
# Without this, HF downloads to ~/.cache/huggingface (OS default).
MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"]            = str(MODELS_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(MODELS_CACHE_DIR)

# --- HuggingFace model identifiers ---
MODEL_FR_EN    : str = "Helsinki-NLP/opus-mt-fr-en"
MODEL_ES_EN    : str = "Helsinki-NLP/opus-mt-es-en"
MODEL_SENTIMENT: str = "distilbert-base-uncased-finetuned-sst-2-english"

# --- Output schema (RUB-6 pág 3 §5) --- exactly 6 columns, no more ---
OUTPUT_COLUMNS: list[str] = [
    "Title", "Year", "Synopsis", "Review",
    "Original_Language", "Sentiment",
]

# --- Columns to translate (RUB-2) ---
TRANSLATABLE_COLUMNS: list[str] = ["Synopsis", "Review"]

# --- Input CSV specs — keys MUST match actual column names in the files ---
# v3.1.0 fix: docente delivered:
#   eng → 'Movie / TV Series' (not 'Title')
#   fr  → 'Année' (with accent, not 'Annee')
#   sp  → 'Título', 'Año', 'Críticas' (with accents, not stripped)
CSV_SPECS: dict[str, dict] = {
    "eng": {
        "filename": "movie_reviews_eng.csv",
        "language": "English",
        "columns": {
            "Movie / TV Series": "Title",
            "Year":              "Year",
            "Synopsis":          "Synopsis",
            "Review":            "Review",
        },
    },
    "fr": {
        "filename": "movie_reviews_fr.csv",
        "language": "French",
        "columns": {
            "Titre":    "Title",
            "Année":    "Year",
            "Synopsis": "Synopsis",
            "Critiques":"Review",
        },
    },
    "sp": {
        "filename": "movie_reviews_sp.csv",
        "language": "Spanish",
        "columns": {
            "Título":   "Title",
            "Año":      "Year",
            "Sinopsis": "Synopsis",
            "Críticas": "Review",
        },
    },
}

# --- Device + seed ---
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
SEED  : int = 42

# --- HF inference settings ---
MAX_INPUT_TOKENS : int  = 512
TRANSLATION_BATCH: int  = 4
SENTIMENT_BATCH  : int  = 8
TRUNCATE_LONG    : bool = True  # explicit truncation for texts > 512 tokens

# --- Output targets ---
OUTPUT_CSV   : Path = OUTPUTS_DIR / "reviews_with_sentiment.csv"
OUTPUT_SQLITE: Path = OUTPUTS_DIR / "reviews.db"
OUTPUT_TABLE : str  = "reviews"

# --- BI palette ---
PALETTE: dict[str, str] = {
    "POSITIVE":   "#2E7D32",
    "NEGATIVE":   "#C62828",
    "English":    "#1565C0",
    "French":     "#6A1B9A",
    "Spanish":    "#E65100",
    "high_conf":  "#1B5E20",
    "mid_conf":   "#F57F17",
    "low_conf":   "#B71C1C",
    "grid":       "#EEEEEE",
    "background": "#FAFAFA",
}

PLOT_DPI          : int   = 150
PLOT_FIGSIZE_WIDE : tuple = (12, 5)
PLOT_FIGSIZE_SQUARE: tuple = (8, 6)
CONF_LOW_THRESHOLD : float = 0.80
CONF_HIGH_THRESHOLD: float = 0.90