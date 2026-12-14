"""Single source of truth for paths, labels and global settings used by the notebooks."""
from pathlib import Path

# --- Paths (all relative to the repository root, so it runs on any machine) ---
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
SUBMISSIONS_DIR = ROOT / "submissions"

TRAIN_CSV = RAW_DIR / "train.csv"
TEST_CSV = RAW_DIR / "test.csv"
SAMPLE_SUBMISSION_CSV = RAW_DIR / "sample_submission.csv"

SENTIMENT_FINDINGS = RESULTS_DIR / "sentiment_findings.csv"   # written by 04, read by 05

ENCODING = "utf-8"

# --- Labels ---
LABELS = ["country", "misc", "pop", "rap", "rb", "rock"]             # sorted: confusion matrices, reports
GENRE_ORDER = ["pop", "rap", "rock", "rb", "misc", "country"]       # by frequency: plots and tables
MUSIC_GENRES = ["pop", "rap", "rock", "rb", "country"]              # misc is mostly not music, so it is left out of the sentiment analysis

# --- Reproducibility ---
SEED = 42

# --- Sentiment (notebook 04) ---
VADER_POS = 0.05    # Hutto & Gilbert (2014) thresholds on the compound score
VADER_NEG = -0.05
