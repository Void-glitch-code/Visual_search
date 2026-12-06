
from fastapi import FastAPI

app = FastAPI(
    title="Visual Search API",
    description="CLIP-powered visual similarity search engine",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Visual Search API is running",
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "visual-search-api",
    }
