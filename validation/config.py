from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_DATA_ROOT = PROJECT_ROOT / "Image&Data" / "validation"
CANDIDATE_ROOT = VALIDATION_DATA_ROOT / "candidates"
APPROVED_ROOT = VALIDATION_DATA_ROOT / "approved"
REJECTED_ROOT = VALIDATION_DATA_ROOT / "rejected"
REVIEW_ROOT = VALIDATION_DATA_ROOT / "review"
METADATA_ROOT = VALIDATION_DATA_ROOT / "metadata"

MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

# Keep disabled until a fresh, independent evaluation supports automation.
AUTO_APPROVE_THRESHOLD = None
AUTO_REJECT_THRESHOLD = None
MIN_CLASS_MARGIN = None
ENABLE_AUTO_APPROVAL = False
ENABLE_AUTO_REJECTION = False

# Calibration-split count constraints, not guarantees of real-world error rates.
MAX_FALSE_ACCEPTS = 1
MAX_FALSE_REJECTS = 3

MIN_IMAGE_WIDTH = 128
MIN_IMAGE_HEIGHT = 128
MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_SIZE_MB = 20
PERCEPTUAL_HASH_SIZE = 8
PERCEPTUAL_HASH_DISTANCE = 5

FOOTWEAR_LABEL = "footwear"
NON_FOOTWEAR_LABEL = "non_footwear"
VALID_LABELS = {FOOTWEAR_LABEL, NON_FOOTWEAR_LABEL}

STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_PENDING = "pending_review"
STATUS_REVIEW = "manual_review"
