from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
MODEL_DIR = OUTPUT_DIR / "final_model"
RAW_DATA_FILE = DATA_DIR / "spam.csv"
CLEAN_DATA_FILE = DATA_DIR / "spam_clean.csv"
MODEL_NAME = "google-bert/bert-base-multilingual-cased"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
RANDOM_SEED = 42
ID2LABEL = {0: "HAM", 1: "SPAM"}
LABEL2ID = {"HAM": 0, "SPAM": 1}
for p in [DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)
