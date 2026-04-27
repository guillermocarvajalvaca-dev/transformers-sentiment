# 🎬 Multilingual Sentiment Analysis Pipeline
### Text Translation & Sentiment Classification using HuggingFace Transformers

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0+cu124-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.6.2-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?style=flat-square&logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> **MSc Data Science & AI · Deep Learning · Project 2**
> Universidad Católica Boliviana "San Pablo" — Santa Cruz de la Sierra, Bolivia

---

## Overview

End-to-end NLP inference pipeline over **30 movie reviews in 3 languages** (English, French, Spanish).
The pipeline unifies all reviews into English via MarianMT neural machine translation, then classifies
each review's sentiment using DistilBERT fine-tuned on SST-2. No training — pure inference.

**Key design decisions:**
- Zero data leakage: English reviews bypass translation entirely (direct to sentiment)
- Strict output schema: exactly 6 columns enforced before any export
- Reproducible: fixed seed, pinned dependencies, global timing log

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[3 CSV Files\n30 reviews\nEN · FR · ES] --> B[Unification\ndata.py]
    B --> C{Language?}
    C -- English --> E[DistilBERT SST-2\nsentiment.py]
    C -- French --> D1[MarianMT\nopus-mt-fr-en]
    C -- Spanish --> D2[MarianMT\nopus-mt-es-en]
    D1 --> E
    D2 --> E
    E --> F[enforce_output_schema\n6 columns only]
    F --> G[reviews_with_sentiment.csv]
    F --> H[reviews.db · SQLite]
```

---

## Results

| Metric | Value |
|---|---|
| Total reviews processed | 30 |
| Languages | English · French · Spanish (10 each) |
| POSITIVE | 15 (50%) |
| NEGATIVE | 15 (50%) |
| DistilBERT confidence — mean | 0.9998 |
| DistilBERT confidence — std | 0.0001 |
| Translation throughput | 0.29 rec/s (CUDA RTX 4050) |
| Sentiment throughput | 0.69 rec/s (CUDA RTX 4050) |

---

## Models Used

| Model | Task | Params | Justification |
|---|---|---|---|
| `Helsinki-NLP/opus-mt-fr-en` | FR → EN | ~77M | MarianMT specific to FR-EN pair. Apache 2.0. Discarded NLLB-200 (2.4 GB cache overhead for 10 records) |
| `Helsinki-NLP/opus-mt-es-en` | ES → EN | ~77M | Same architecture as FR-EN — consistent pipeline design |
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment | ~67M | Fine-tuned on SST-2. Native {POSITIVE, NEGATIVE} labels. 50% faster than BERT-base |

All models are public on HuggingFace Hub — no API key required.

---

## Project Structure

```
transformers_sentiment/
├── data/
│   └── raw/                        ← Input CSVs (provided by instructor)
│       ├── movie_reviews_eng.csv
│       ├── movie_reviews_fr.csv
│       └── movie_reviews_sp.csv
├── experiments/                    ← JSON schemas + PNG visualizations (auto-generated)
│   ├── M1_translation_fr/
│   ├── M2_translation_es/
│   └── M3_sentiment_distilbert/
├── notebooks/
│   └── translation_sentiment_pipeline.ipynb   ← Main deliverable (15 cells)
├── outputs/                        ← Final artifacts (auto-generated)
│   ├── reviews_with_sentiment.csv  ← 30 rows · 6 columns
│   └── reviews.db                  ← SQLite · table: reviews
├── src/                            ← Modular pipeline package
│   ├── config.py                   ← Paths · model IDs · schema · palette
│   ├── data.py                     ← CSV loading · normalization · validation
│   ├── translator.py               ← MarianMT inference (FR+ES → EN)
│   ├── sentiment.py                ← DistilBERT SST-2 classification
│   ├── exporter.py                 ← enforce_output_schema · CSV · SQLite
│   ├── metrics.py                  ← Timing · confidence · JSON schemas
│   ├── visualizer.py               ← 5 BI plots with storytelling titles
│   └── utils.py                    ← TIMING_LOG · logger · seed · decorators
├── tests/
│   └── test_pipeline.py            ← 23 unit tests · 59% coverage
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### Prerequisites

- Python 3.11.9
- CUDA 12.4 compatible GPU (CPU viable, ~1 min total)
- Internet connection for first run (model download ~700 MB)

### Setup

```powershell
# Clone and enter the project
git clone <your-repo-url>
cd transformers_sentiment

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Run

```powershell
# Launch notebook
jupyter notebook notebooks/translation_sentiment_pipeline.ipynb
```

Execute cells 1 → 15 in order. On first run, models download automatically to `models_cache/`
and are cached for subsequent runs.

### Verify outputs

```powershell
Get-ChildItem outputs\, experiments\ -Recurse -File |
  Select-Object Name, @{N='KB';E={[math]::Round($_.Length/1KB,1)}} |
  Format-Table -AutoSize
```

---

## Output Schema

The final CSV (`reviews_with_sentiment.csv`) contains **exactly 6 columns** per rubric spec:

| Column | Description |
|---|---|
| `Title` | Movie or TV series name |
| `Year` | Release year |
| `Synopsis` | Plot summary (translated to English) |
| `Review` | Critical review (translated to English) |
| `Original_Language` | Source language: English · French · Spanish |
| `Sentiment` | Classification result: POSITIVE · NEGATIVE |

---

## Limitations

- **Translation quality:** MarianMT (~77M params) provides functional but imperfect translations.
  Nuanced expressions, idioms, and culturally-specific references may lose fidelity.
  This affects downstream sentiment classification for non-English reviews.

- **No ground truth:** Sentiment labels reflect the model's classification, not manually verified
  annotations. Accuracy metrics (F1, precision/recall) are not reported — there are no reference
  labels to compare against.

- **Binary classification only:** DistilBERT SST-2 is strictly binary by architecture.
  Ambiguous or mixed-sentiment reviews are forced into POSITIVE or NEGATIVE.

- **Dataset size:** 30 records is sufficient for inference demonstration but insufficient
  for statistically robust evaluation of model performance.

---

## Tech Stack

| Tool | Version | Role |
|---|---|---|
| Python | 3.11.9 | Runtime |
| PyTorch | 2.6.0+cu124 | Deep learning backend |
| HuggingFace Transformers | 5.6.2 | Model loading & inference |
| pandas | 3.0.2 | Data manipulation |
| SQLite (stdlib) | — | Persistence layer |
| matplotlib / seaborn | 3.10.9 / 0.13.2 | Visualization |
| scikit-learn | 1.8.0 | Metrics support |
| pytest | — | Unit testing (23 tests) |

---

## Academic Context

**Course:** Deep Learning · MSc Data Science & AI
**Institution:** Universidad Católica Boliviana "San Pablo" — UCB
**Project:** 2 of 2 · Pure inference pipeline (no training)
**Contrast with Project 1:** RN_01 required training + transfer learning on image data.
This project demonstrates production-grade NLP inference architecture with modular design,
strict schema enforcement, and BI-quality reporting.

---

## Author

**Guillermo Carvajal Vaca**
MSc Data Science & AI · UCB San Pablo · Santa Cruz de la Sierra, Bolivia
7 years background in financial compliance (AML/CFT · ASFI · GAFI frameworks)
Transitioning toward AI Engineering — AI Agent Orchestrator · Financial Compliance AI Architect

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/josé-guillermo-carvajal-vaca-3800b1229)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/guillermocarvajalvaca-dev)

---

*Pipeline executed on HP Victus · RTX 4050 Laptop GPU · CUDA 12.4 · Windows 11*
