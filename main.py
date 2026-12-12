
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from ML.embedding import CLIPEmbedder
from database.retrieval import search_similar_images
from database.redis_client import connect_redis, close_redis
from security.algorithms.leaky_bucket import enforce_leaky_bucket
from fastapi import Request


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_ROOT = (
    BASE_DIR / "data" / "dataset" / "dataset"
).resolve()

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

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


# --------------------------------------------------
# Image validation
# --------------------------------------------------

def validate_image(
    contents: bytes,
    declared_content_type: str
) -> Image.Image:
    """
    Validate actual image format, integrity and dimensions.
    Return a decoded RGB image.
    """

    try:
        # Open and inspect the actual image format
        image = Image.open(BytesIO(contents))

        actual_format = image.format
        expected_format = MIME_FORMAT_MAP.get(declared_content_type)

        # Verify declared MIME against decoded image format
        if actual_format != expected_format:
            raise HTTPException(
                status_code=400,
                detail="Declared file type does not match actual image format."
            )

        # Prevent excessively large decoded images
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail="Image dimensions are too large."
            )

        # Verify image integrity
        image.verify()

        # Reopen because verify() invalidates the image object
        image = Image.open(BytesIO(contents))

        image.load()

        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail="Image dimensions are too large."
            )

        return image.convert("RGB")

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large."
        )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )



async def read_and_validate_upload(file: UploadFile) -> Image.Image:
    """
    Validate declared MIME type, file size and image contents.
    """

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WebP images are supported."
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    return validate_image(contents,file.content_type)


def get_embedder():
    """
    Retrieve the loaded CLIP model or return HTTP 503.
    """

    embedder = getattr(app.state, "embedder", None)

    if embedder is None:
        raise HTTPException(
            status_code=503,
            detail="CLIP model is not available."
        )

    return embedder


# --------------------------------------------------
# Application lifespan
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = None

    # Redis is mandatory: don't start without rate-limit infrastructure.
    print("Connecting to Redis...")
    await connect_redis()
    print("Redis connected successfully.")

    try:
        print("Loading CLIP model...")

        app.state.embedder = CLIPEmbedder()

        print(
            f"CLIP loaded successfully on "
            f"{app.state.embedder.device}"
        )

        yield

    finally:
        print("Shutting down Visual Search API...")

        app.state.embedder = None
        await close_redis()

        print("Redis connection closed.")




# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Visual Search API",
    description="CLIP-powered visual similarity search engine",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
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
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    embedder = getattr(app.state, "embedder", None)

    return {
        "status": "ok" if embedder is not None else "starting",
        "service": "visual-search-api",
        "model_loaded": embedder is not None,
        "device": str(embedder.device) if embedder else None,
    }


# --------------------------------------------------
# Embedding endpoint
# --------------------------------------------------


@app.post("/api/v1/embed")
async def generate_embedding(
    request: Request,
    file: UploadFile = File(...),
):
    client_ip = request.client.host if request.client else None

    if not client_ip:
        raise HTTPException(
            status_code=400,
            detail="Unable to identify client."
        )

    await enforce_leaky_bucket(
        client_ip=client_ip,
        endpoint="embed",
        capacity=20,
        leak_interval_seconds=3,
    )

    image = await read_and_validate_upload(file)

    embedder = get_embedder()

    embedding = await run_in_threadpool(
        embedder.encode_image,
        image
    )

    return {
        "status": "success",
        "message": "Image embedded successfully",
        "dimension": int(embedding.shape[0]),
        "device": str(embedder.device),
    }



# --------------------------------------------------
# Image search endpoint
# --------------------------------------------------


@app.post("/api/v1/search")
async def search_images(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(default=10, ge=1, le=50),
):
    client_ip = request.client.host if request.client else None

    if not client_ip:
        raise HTTPException(
            status_code=400,
            detail="Unable to identify client."
        )

    await enforce_leaky_bucket(
        client_ip=client_ip,
        endpoint="search",
        capacity=10,
        leak_interval_seconds=6,
    )

    image = await read_and_validate_upload(file)

    embedder = get_embedder()

    embedding = await run_in_threadpool(
        embedder.encode_image,
        image
    )

    results = await run_in_threadpool(
        search_similar_images,
        embedding,
        top_k
    )

    for result in results:
        result["image_url"] = (
            "/api/v1/images/"
            + quote(result["image_path"], safe="/")
        )

    return {
        "status": "success",
        "query": {
            "filename": file.filename,
            "embedding_dimension": int(embedding.shape[0]),
        },
        "total_results": len(results),
        "results": results,
    }


# --------------------------------------------------
# Dataset image serving endpoint
# --------------------------------------------------
@app.get("/api/v1/images/{image_path:path}")
async def get_dataset_image(image_path: str):

    requested_path = (DATASET_ROOT / image_path).resolve()

    # Prevent directory traversal
    if not requested_path.is_relative_to(DATASET_ROOT):
        raise HTTPException(
            status_code=400,
            detail="Invalid image path."
        )

    # Restrict supported image formats BEFORE checking existence
    if requested_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    # Check file existence
    if not requested_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    return FileResponse(requested_path)


