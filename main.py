
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ML.embedding import CLIPEmbedder
from io import BytesIO

from fastapi import File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from fastapi import Query

from database.retrieval import search_similar_images
from pathlib import Path
from fastapi.responses import FileResponse
from urllib.parse import quote
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent

DATASET_ROOT = (
    BASE_DIR / "data" / "dataset" / "dataset"
).resolve()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading CLIP model...")

    app.state.embedder = CLIPEmbedder()

    print(f"CLIP loaded successfully on {app.state.embedder.device}")

    yield

    print("Shutting down Visual Search API...")
    app.state.embedder = None


app = FastAPI(
    title="Visual Search API",
    description="CLIP-powered visual similarity search engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
@app.post("/api/v1/embed")
async def generate_embedding(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WebP images are supported."
        )

    contents = await file.read(10 * 1024 * 1024 + 1)

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents)).convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    embedder = app.state.embedder

    embedding = await run_in_threadpool(
        embedder.encode_image,
        image
    )

    return {
        "status": "success",
        "message": "Image embedded successfully",
        "dimension": int(embedding.shape[0]),
        "device": str(embedder.device)
    }


@app.post("/api/v1/search")
async def search_images(
    file: UploadFile = File(...),
    top_k: int = Query(default=10, ge=1, le=50)
):
    # Validate uploaded file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WebP images are supported."
        )

    # Enforce 10 MB upload limit
    contents = await file.read(10 * 1024 * 1024 + 1)

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    # Validate and decode image
    try:
        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents)).convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # Retrieve loaded CLIP model
    embedder = app.state.embedder

    if embedder is None:
        raise HTTPException(
            status_code=503,
            detail="CLIP model is not available."
        )

    # Generate CLIP embedding
    embedding = await run_in_threadpool(
        embedder.encode_image,
        image
    )

    # Search PostgreSQL using HNSW
    results = await run_in_threadpool(
        search_similar_images,
        embedding,
        top_k
    )
    for result in results:
        result["image_url"] = (
        "/api/v1/images/" + quote(result["image_path"], safe="/")
    )

    return {
    "status": "success",
    "query": {
        "filename": file.filename,
        "embedding_dimension": int(embedding.shape[0])
    },
    "total_results": len(results),
    "results": results
}

@app.get("/api/v1/images/{image_path:path}")
async def get_dataset_image(image_path: str):

    requested_path = (DATASET_ROOT / image_path).resolve()
    print("DATASET_ROOT:", DATASET_ROOT)
    print("IMAGE_PATH:", repr(image_path))
    print("RESOLVED_PATH:", requested_path)
    print("FILE_EXISTS:", requested_path.is_file())

    # Prevent directory traversal
    if not requested_path.is_relative_to(DATASET_ROOT):
        raise HTTPException(
            status_code=400,
            detail="Invalid image path."
        )

    # Check file existence
    if not requested_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    # Restrict supported image formats
    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp"}

    if requested_path.suffix.lower() not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    return FileResponse(requested_path)    
    