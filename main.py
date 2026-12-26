import logging
import time

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from models.embedding import CLIPEmbedder
from database.retrieval import search_similar_images
from database.redis_client import connect_redis, close_redis, get_redis
from redis.exceptions import RedisError

from validation.semantic_validator import SemanticValidator

from security.algorithms.leaky_bucket import enforce_leaky_bucket
from security.request_body_limit import RequestBodyLimitMiddleware


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger("visual_search")


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_ROOT = (
    BASE_DIR / "Image&Data" / "dataset" / "dataset"
).resolve()

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_REQUEST_BODY_SIZE = MAX_UPLOAD_SIZE + (1024 * 1024)

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

MIME_FORMAT_MAP = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

NOT_FOOTWEAR_MESSAGE = (
    "This doesn't look like footwear. Please upload a shoe image."
)


# --------------------------------------------------
# Image validation
# --------------------------------------------------

def validate_image(
    contents: bytes,
    declared_content_type: str,
) -> Image.Image:
    """
    Validate actual image format, integrity and dimensions.
    Return a decoded RGB image.
    """

    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format != MIME_FORMAT_MAP.get(declared_content_type):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Declared file type does not match "
                        "actual image format."
                    ),
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large.",
                )

            image.verify()

        # verify() leaves the image unusable, so reopen it.
        with Image.open(BytesIO(contents)) as image:
            return image.convert("RGB")

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large.",
        )

    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image.",
        )


async def read_and_validate_upload(
    file: UploadFile,
) -> Image.Image:
    """
    Validate declared MIME type, file size and image contents.
    """

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WebP images are supported.",
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB.",
        )

    return await run_in_threadpool(
        validate_image, contents, file.content_type
    )


# --------------------------------------------------
# Request helpers
# --------------------------------------------------

def get_client_ip(request: Request) -> str:
    client_ip = request.client.host if request.client else None

    if not client_ip:
        raise HTTPException(
            status_code=400,
            detail="Unable to identify client.",
        )

    return client_ip


# --------------------------------------------------
# Model and validator accessors
# --------------------------------------------------

def get_embedder():
    """
    Retrieve the loaded CLIP model or return HTTP 503.
    """

    embedder = getattr(app.state, "embedder", None)

    if embedder is None:
        raise HTTPException(
            status_code=503,
            detail="CLIP model is not available.",
        )

    return embedder


def get_validator():
    """
    Retrieve the loaded semantic validator or return HTTP 503.
    """

    validator = getattr(app.state, "validator", None)

    if validator is None:
        raise HTTPException(
            status_code=503,
            detail="Semantic validator is not available.",
        )

    return validator


def is_blocked(result) -> bool:
    """Temporary margin gate until thresholds are calibrated."""

    return result.decision == "rejected" or (
        result.decision == "manual_review" and result.margin <= 0
    )


def format_validation_result(result, enforced: bool = False):
    """
    Convert SemanticValidationResult into JSON-safe API data.
    """

    return {
        "mode": "enforced" if enforced else "shadow",
        "decision": result.decision,
        "reason": result.reason,
        "footwear_score": round(
            result.footwear_score, 6
        ),
        "non_footwear_score": round(
            result.non_footwear_score, 6
        ),
        "margin": round(result.margin, 6),
        "best_footwear_group": result.best_footwear_group,
        "best_non_footwear_group": result.best_non_footwear_group,
        "group_scores": {
            name: round(score, 6)
            for name, score in result.group_scores.items()
        },
        "enforced": enforced,
    }


# --------------------------------------------------
# Application lifespan
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = None
    app.state.validator = None

    logger.info("Connecting to Redis...")

    await connect_redis()

    logger.info("Redis connected successfully.")

    try:
        logger.info("Loading CLIP model...")

        app.state.embedder = CLIPEmbedder()

        logger.info(
            "CLIP loaded successfully | device=%s",
            app.state.embedder.device,
        )

        logger.info("Initialising semantic validator...")

        app.state.validator = SemanticValidator(
            app.state.embedder
        )

        logger.info(
            "Semantic validator initialised | "
            "groups=%d | search_mode=enforced",
            len(app.state.validator.group_embeddings),
        )

        yield

    finally:
        logger.info("Shutting down Visual Search API...")

        app.state.validator = None
        app.state.embedder = None

        await close_redis()

        logger.info("Redis connection closed.")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Visual Search API",
    description=(
        "CLIP-powered visual similarity search engine "
        "with semantic upload validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# HTTP request logging middleware
# --------------------------------------------------

@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next,
):
    start_time = time.perf_counter()
    method = request.method

    try:
        response = await call_next(request)

    except Exception:
        duration_ms = (
            time.perf_counter() - start_time
        ) * 1000

        route = request.scope.get("route")
        path = route.path if route else "<unmatched>"

        logger.exception(
            "Request failed | method=%s | path=%s | "
            "duration_ms=%.2f",
            method,
            path,
            duration_ms,
        )

        raise

    duration_ms = (
        time.perf_counter() - start_time
    ) * 1000

    route = request.scope.get("route")
    path = route.path if route else "<unmatched>"

    log_message = (
        "Request completed | method=%s | "
        "path=%s | status=%s | duration_ms=%.2f"
    )

    log_args = (
        method,
        path,
        response.status_code,
        duration_ms,
    )

    if response.status_code >= 500:
        logger.error(log_message, *log_args)

    elif response.status_code >= 400:
        logger.warning(log_message, *log_args)

    else:
        logger.info(log_message, *log_args)

    return response


# --------------------------------------------------
# Middleware configuration
# --------------------------------------------------

app.add_middleware(
    RequestBodyLimitMiddleware,
    max_body_size=MAX_REQUEST_BODY_SIZE,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# --------------------------------------------------
# Basic endpoints
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Visual Search API is running",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    embedder = getattr(app.state, "embedder", None)
    validator = getattr(app.state, "validator", None)

    model_loaded = embedder is not None
    validator_loaded = validator is not None
    redis_available = False

    try:
        await get_redis().ping()
        redis_available = True

    except (RedisError, RuntimeError):
        redis_available = False

    healthy = (
        model_loaded
        and validator_loaded
        and redis_available
    )

    if healthy:
        health_status = "ok"
    elif not model_loaded or not validator_loaded:
        health_status = "starting"
    else:
        health_status = "degraded"

    return JSONResponse(
        status_code=200 if healthy else 503,
        content={
            "status": health_status,
            "service": "visual-search-api",
            "model_loaded": model_loaded,
            "validator_loaded": validator_loaded,
            "validation_mode": "enforced",
            "redis_available": redis_available,
            "device": (
                str(embedder.device)
                if embedder
                else None
            ),
        },
    )


# --------------------------------------------------
# Embedding endpoint (validation stays in shadow mode)
# --------------------------------------------------

@app.post("/api/v1/embed")
async def generate_embedding(
    request: Request,
    file: UploadFile = File(...),
):
    await enforce_leaky_bucket(
        client_ip=get_client_ip(request),
        endpoint="embed",
        capacity=20,
        leak_interval_seconds=3,
    )

    image = await read_and_validate_upload(file)

    try:
        embedder = get_embedder()
        validator = get_validator()

        # Encode the image exactly once.
        embedding = await run_in_threadpool(
            embedder.encode_image,
            image,
        )

        # Score the existing embedding.
        validation_result = await run_in_threadpool(
            validator.score_embedding,
            embedding,
        )

        return {
            "status": "success",
            "message": "Image embedded successfully",
            "dimension": int(embedding.shape[0]),
            "device": str(embedder.device),
            "validation": format_validation_result(
                validation_result
            ),
        }

    finally:
        image.close()
        await file.close()


# --------------------------------------------------
# Image search endpoint
# --------------------------------------------------

@app.post("/api/v1/search")
async def search_images(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(
        default=10,
        ge=1,
        le=50,
    ),
):
    await enforce_leaky_bucket(
        client_ip=get_client_ip(request),
        endpoint="search",
        capacity=10,
        leak_interval_seconds=6,
    )

    image = await read_and_validate_upload(file)

    try:
        embedder = get_embedder()
        validator = get_validator()

        # Step 1: Generate one image embedding.
        embedding = await run_in_threadpool(
            embedder.encode_image,
            image,
        )

        # Step 2: Semantic scoring using the same embedding.
        validation_result = await run_in_threadpool(
            validator.score_embedding,
            embedding,
        )

        # Step 3: Reject non-footwear before touching the database.
        if is_blocked(validation_result):
            logger.info(
                "Upload rejected | margin=%.4f | group=%s",
                validation_result.margin,
                validation_result.best_non_footwear_group,
            )
            raise HTTPException(
                status_code=422,
                detail=NOT_FOOTWEAR_MESSAGE,
            )

        # Step 4: Retrieve similar images.
        results = await run_in_threadpool(
            search_similar_images,
            embedding,
            top_k,
        )

        for result in results:
            result["image_url"] = (
                "/api/v1/images/"
                + quote(
                    result["image_path"],
                    safe="/",
                )
            )

        return {
            "status": "success",
            "query": {
                "filename": file.filename,
                "embedding_dimension": int(
                    embedding.shape[0]
                ),
            },
            "validation": format_validation_result(
                validation_result,
                enforced=True,
            ),
            "total_results": len(results),
            "results": results,
        }

    finally:
        image.close()
        await file.close()


# --------------------------------------------------
# Dataset image serving endpoint
# --------------------------------------------------

@app.get("/api/v1/images/{image_path:path}")
async def get_dataset_image(image_path: str):

    requested_path = (
        DATASET_ROOT / image_path
    ).resolve()

    if not requested_path.is_relative_to(DATASET_ROOT):
        raise HTTPException(
            status_code=400,
            detail="Invalid image path.",
        )

    if requested_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format.",
        )

    if not requested_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found.",
        )

    return FileResponse(requested_path)