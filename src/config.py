from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "Image&Data"

RAW_DIR = DATA_ROOT / "raw"
DATASET_DIR = DATA_ROOT / "dataset" / "dataset"
PROCESSED_DIR = DATA_ROOT / "processed"