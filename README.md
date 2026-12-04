# Decoding the Rhythms of Emotion — Text Mining 2026/27 (NOVA IMS), Group 15

Raya Daher Alkhatib (20241416), Daniyal Ahmad (20241831), Shaahir Racharla (20241419), Pedro Ambar (20231709)

Genre identification from song lyrics (Kaggle, Macro F1) and sentiment analysis of lyrics across genres.
**The notebooks are the report**: read and run them in order 01 → 05.

## Results at a glance

| | Value |
|---|---|
| Final classifier | Class-balanced Linear SVM (`C = 0.15`) on sublinear word TF-IDF (unigrams + bigrams) plus lyrics-derived structural features |
| 5-fold CV Macro F1 (development set) | 0.5528 |
| Holdout Macro F1 / accuracy | 0.5584 / 0.6718 |
| Kaggle public Macro F1 | 0.5728 (`Group15_Version03.csv`) |
| Sentiment | VADER (NLTK) scored line by line on about 127,000 songs of the five music genres; TextBlob as a check |

## Contents

```
.
├── data/
│   ├── raw/            ← place train.csv, test.csv, sample_submission.csv here
│   └── processed/      ← files passed between notebooks (written by 02, read by 03 and 04)
├── notebooks/
│   ├── _setup.py                     shared setup, run by every notebook with %run ./_setup.py
│   ├── 01_eda.ipynb                  Abstract, Introduction, Data exploration
│   ├── 02_preprocessing.ipynb        Cleaning; writes train_clean.pkl / test_clean.pkl
│   ├── 03_genre_classification.ipynb Experiments, final model, evaluation, Kaggle submission
│   ├── 04_sentiment_analysis.ipynb   Sentiment method checks and research questions SQ1–SQ5
│   └── 05_conclusion_annexes.ipynb   Conclusion, References, Annexes
├── src/
│   ├── config.py           paths, labels, seed and sentiment thresholds
│   ├── data.py             loads the processed files passed between notebooks
│   ├── sentiment.py        line-level VADER, TextBlob, profanity word list (notebook 04)
│   ├── stats.py            Kruskal-Wallis, Cliff's delta, Holm, bootstrap CIs (notebook 04)
│   └── viz.py              genre colour map (notebook 04)
├── results/            sentiment_findings.csv (written by 04, read by 05)
├── submissions/        Group15_Version03.csv (rewritten by notebook 03)
├── tests/              pytest checks for src/ (python -m pytest -q)
└── scripts/run_all.py  runs 01 → 05 in order
```

## Setup

Python **3.11** (3.12 also works).

```bash
# conda
conda env create -f environment.yml && conda activate text-mining-lyrics
# or venv
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # add -r requirements-dev.txt for pytest
```

Place the three competition CSVs in `data/raw/`.
Notebook 04 downloads NLTK's `vader_lexicon` on its first run, so that run needs internet access.

`gensim` is not in `requirements.txt`: it is only used by commented-out experiment cells in notebook 03 (FastText,
Doc2Vec). Install it (`pip install gensim==4.3.3`) only if you want to re-run those cells.

## Run

Open the notebooks in order 01 → 05 and run each from top to bottom, or run them all from the repository root:

```bash
python scripts/run_all.py --fresh      # --fresh first empties data/processed/
```

Notebook 02 must run before 03 and 04 (they read its output), and 04 before 05.

## Hardware and runtime

A full run takes about 20 minutes on a 2-core laptop with 8 GB of RAM: notebooks 03 and 04 about 9 minutes each, the
others a minute or less. No GPU is needed.

## Libraries

scikit-learn (vanilla), NLTK, TextBlob, pandas, NumPy, SciPy, Matplotlib and Seaborn (plus Gensim for the commented-out
cells). No XGBoost, LightGBM, CatBoost, imbalanced-learn, AutoML, or pretrained models or embeddings.

## Kaggle

The final submission is `Group15_Version03.csv`, written by the Kaggle submission cell in Section 13 of notebook 03.
The other submissions and their public scores are listed in the same section.
