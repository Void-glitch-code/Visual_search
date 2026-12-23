
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_DATA_ROOT = (
    PROJECT_ROOT / "Image&Data" / "validation"
)

CANDIDATE_ROOT = VALIDATION_DATA_ROOT / "candidates"
APPROVED_ROOT = VALIDATION_DATA_ROOT / "approved"
REJECTED_ROOT = VALIDATION_DATA_ROOT / "rejected"
REVIEW_ROOT = VALIDATION_DATA_ROOT / "review"

METADATA_ROOT = VALIDATION_DATA_ROOT / "metadata"

# CLIP configuration
MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

# Classification configuration
# These values are initial placeholders, not calibrated probabilities.
AUTO_APPROVE_THRESHOLD = None
AUTO_REJECT_THRESHOLD = None
MIN_CLASS_MARGIN = None

# A candidate between reject and approve thresholds
# goes to manual review.
ENABLE_AUTO_APPROVAL = False
ENABLE_AUTO_REJECTION = False

# Image validation
MIN_IMAGE_WIDTH = 128
MIN_IMAGE_HEIGHT = 128
MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_SIZE_MB = 20

# Duplicate detection
PERCEPTUAL_HASH_SIZE = 8
PERCEPTUAL_HASH_DISTANCE = 5

# Classification labels
FOOTWEAR_LABEL = "footwear"
NON_FOOTWEAR_LABEL = "non_footwear"

# Review statuses
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_PENDING = "pending_review"
STATUS_REVIEW = "manual_review"
