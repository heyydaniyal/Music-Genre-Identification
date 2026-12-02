# Decoding the Rhythms of Emotion — Text Mining 2026/27 (NOVA IMS)

Genre classification (Kaggle, macro F1) and sentiment analysis of song lyrics.
**The notebooks are the report**: run them in order 01 → 05.

## Structure

```
Music-Genre-Identification/
├── data/
│   ├── raw/            ← put train.csv, test.csv, sample_submission.csv here (git-ignored)
│   └── processed/      ← files passed between notebooks (git-ignored, written by 02)
├── notebooks/
│   ├── _setup.py                     shared setup, run by every notebook with %run ./_setup.py
│   ├── 01_eda.ipynb                  Abstract, Introduction, Data exploration
│   ├── 02_preprocessing.ipynb        Cleaning; writes train_clean.pkl / test_clean.pkl
│   ├── 03_genre_classification.ipynb Experiments, final model, evaluation, Kaggle submission
│   ├── 04_sentiment_analysis.ipynb   Sentiment method checks and research questions
│   └── 05_conclusion_annexes.ipynb   Conclusion, References, Annexes
├── src/
│   ├── config.py           paths, labels, seed and sentiment thresholds
│   ├── data.py             load the processed files passed between notebooks
│   ├── sentiment.py        line-level VADER, TextBlob, profanity list (notebook 04)
│   ├── stats.py            Kruskal-Wallis, Cliff's delta, Holm, bootstrap CIs (notebook 04)
│   └── viz.py              genre colour map (notebook 04)
├── tests/              pytest checks for src/ (python -m pytest -q)
├── results/            sentiment_findings.csv (written by 04, read by 05), submission_log.csv (kept by hand)
├── submissions/        Group15_VersionNN.csv
├── docs/               decision log, AI-assistance log, defence notes (docs/explanations/)
└── scripts/run_all.py  executes 01→05 in order (QA)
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

Download the competition data and place the three CSVs in `data/raw/`.
Notebook 04 downloads NLTK's `vader_lexicon` on its first run, so that run needs internet access.

The notebooks are committed **with their outputs**, because the outputs are part of the report. Do not install
`nbstripout` or any other filter that strips outputs on commit.

## Hardware and runtime

A full run (01 → 05) takes about 20 minutes on a 2-core machine with 8 GB of RAM (measured with
`scripts/run_all.py --fresh`): notebooks 03 and 04 about 9 minutes each, the others a minute or less. 8 GB of RAM is
enough.

## Run

Open the notebooks in order 01 → 05, or run them all:

```bash
python scripts/run_all.py --fresh
```

Run all five notebooks in one go on one machine right before delivery, so every saved output comes from the same run.

## Code rules

1. **Shared logic lives in `src/`** only when more than one cell or notebook uses it; `src/` keeps only code the
   notebooks actually use.
2. **Paths, labels and the seed** come from `src/config.py`.
3. **Notebooks orchestrate and narrate.** Every cell has one purpose and a markdown "why" around it. Experiments that
   informed a decision but are not part of the final solution stay in the notebook, commented out, with their results
   in markdown.
4. **Allowed stack only:** scikit-learn (vanilla), NLTK, Gensim, TextBlob, pandas, NumPy, SciPy, Matplotlib, Seaborn.
   Never: XGBoost, LightGBM, CatBoost, imbalanced-learn, AutoML, pretrained models or embeddings.

## Kaggle

Submission files are named `Group15_VersionNN.csv`. Record every submission (file, change tested, public score) in
`results/submission_log.csv`. The final submission is `Group15_Version03.csv`, written by the Kaggle submission cell in
Section 13 of notebook 03.
