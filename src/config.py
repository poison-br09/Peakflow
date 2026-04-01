"""Central configuration for the expense classification pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

RANDOM_SEED = 42

TEXT_MAX_FEATURES = 5000       # TF-IDF vocabulary cap
TEXT_NGRAM_RANGE = (1, 2)      # unigrams + bigrams
TEXT_MIN_DF = 2                # ignore terms in < 2 docs

TEST_SIZE = 0.20
CV_FOLDS = 5
