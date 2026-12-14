# Visual Search System

A CLIP-powered visual similarity search system for footwear. Upload a footwear image and retrieve visually similar images from a 50,025-image dataset using deep image embeddings and approximate nearest-neighbour search.

> **Project status:** Local development prototype. The core React/Vite–FastAPI–CLIP–PostgreSQL/pgvector search flow has been integrated locally. Backend lifecycle, image validation, API security, Redis-backed rate limiting, health checks, and CORS have been exercised through private local tests. Resource-hardening work is still in progress; this is not a production deployment.

## Overview

1. A user uploads a footwear image through the React interface or API.
2. FastAPI checks the declared MIME type, file size, image format, integrity, and dimensions.
3. CLIP ViT-B/32 generates a normalised 512-dimensional image embedding.
4. PostgreSQL with pgvector retrieves nearest neighbours using cosine distance and an HNSW index.
5. FastAPI returns result metadata, similarity scores, and dataset image URLs.
6. React displays the retrieved dataset images.

This is an **image retrieval system**, not an e-commerce application. Retailer links, prices, carts, and purchasing are not implemented.

## Architecture

```text
React + Vite (localhost:5173)
          |
          | multipart image upload
          v
       FastAPI (localhost:8000)
          |
          +----> Redis-backed Leaky Bucket rate limiter
          |
          +----> Image validation and decoding
          |
          v
    CLIP ViT-B/32
    512-dimensional embedding
          |
          v
  PostgreSQL 16 + pgvector
          |
          +----> HNSW approximate nearest-neighbour search
          |
          v
       FastAPI
          |
          +----> Dataset image-serving endpoint
          |
          v
    React results grid
```

Redis is a required dependency for API rate limiting. If Redis is unavailable, protected endpoints fail closed rather than silently accepting unmetered requests.

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| HTTP client / UI | Axios, React Router, Recharts, Lucide React |
| Backend | Python 3.10, FastAPI, Uvicorn |
| Image processing | Pillow |
| ML model | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) |
| Embeddings | NumPy, 512-dimensional float32 vectors |
| Database | PostgreSQL 16, pgvector 0.8.7 |
| Vector index | HNSW with cosine distance |
| Rate limiting | Redis 7, Redis Lua script, Leaky Bucket algorithm |
| Local services | Docker Desktop / WSL2 |

## Dataset

The project uses the UT Zappos50K footwear dataset.

| Category | Images |
|---|---:|
| Boots | 12,832 |
| Sandals | 5,741 |
| Shoes | 30,169 |
| Slippers | 1,283 |
| **Total** | **50,025** |

The full embedding matrix has shape `(50025, 512)`. Embeddings are float32 and L2-normalised. The generated index and dataset files are local assets and are not committed to the public repository.

The FastAPI image-serving endpoint currently resolves dataset images under:

```text
Image&Data/dataset/dataset/
```

The full index has already been generated and migrated to PostgreSQL. Do not regenerate or migrate the full index during normal application startup.

## Repository layout

Representative layout based on the current project structure. Local test files and `pytest.ini` are intentionally excluded from Git by project choice.

```text
Visual_search/
├── database/
│   ├── config.py
│   ├── connections.py
│   ├── redis_client.py
│   ├── retrieval.py
│   └── migrate_embedding.py
├── frontend/                 # React + Vite application
├── Image&Data/
│   └── dataset/dataset/      # Local UT Zappos50K image files
├── models/
│   ├── embedding.py
│   └── similarity.py
├── security/
│   └── algorithms/
│       └── leaky_bucket.py
├── src/                      # Data preparation and evaluation scripts
├── tests/                    # Private local test suite; intentionally gitignored
├── .env                      # Local secrets; gitignored
├── .env.example              # Safe configuration template
├── .gitignore
├── compose.yaml
├── main.py
├── requirements.txt
└── README.md
```

Large dataset files, generated model/index artifacts, the Python virtual environment, test sources, and local configuration are excluded from version control according to `.gitignore`.

## Prerequisites

- Python 3.10 and a project virtual environment.
- Node.js and npm compatible with the installed Vite version.
- Docker Desktop with WSL2 on Windows, or a working Docker Engine.
- NVIDIA GPU and a compatible PyTorch/CUDA installation for GPU inference. CPU inference may work but will be slower.
- Local dataset assets and a populated PostgreSQL vector table.

## Configuration

Create `.env` in the repository root. Never commit the real `.env` file. The committed `.env.example` should contain placeholders only.

```dotenv
DB_HOST=localhost
DB_PORT=5433
DB_NAME=visual_search
DB_USER=visual
DB_PASSWORD=replace_with_your_local_password
REDIS_URL=redis://localhost:6379/0
```

The configuration loader uses `load_dotenv(..., override=False)`: environment variables already supplied by the operating system or deployment environment take precedence over values in `.env`.

Do not paste credentials, connection URLs containing passwords, or secret values into issues, logs, screenshots, or documentation.

## Run locally

### 1. Start PostgreSQL and Redis

From the repository root:

```powershell
docker compose up -d db redis
docker ps
```

Check PostgreSQL readiness:

```powershell
docker exec -it visual-search-db pg_isready -U visual -d visual_search
```

Check Redis:

```powershell
docker exec -it visual-search-redis redis-cli ping
```

The Compose configuration uses the existing external Docker volume `visual_search_data` for PostgreSQL persistence. Do not run `docker compose down -v` or remove that volume as part of normal development; doing so can destroy the migrated vector data.

PostgreSQL is exposed locally on host port `5433` and Redis is bound to `127.0.0.1:6379`.

### 2. Start FastAPI

From the repository root in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

API base URL:

```text
http://localhost:8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

Health/readiness endpoint:

```text
http://localhost:8000/health
```

The API lifespan connects to Redis and loads the CLIP model at startup. Redis connection failure prevents the application from completing startup. On shutdown, the model reference is cleared and Redis is closed.

### 3. Start React

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite normally serves the frontend at:

```text
http://localhost:5173
```

The frontend API base URL should point to `http://localhost:8000` during local development.

## API reference

### `GET /`

Returns a basic service-running response. This is not the full dependency readiness check.

```bash
curl http://localhost:8000/
```

### `GET /health`

Checks whether the CLIP model is loaded and Redis responds to `PING`. It returns HTTP `200` only when both are available; otherwise it returns HTTP `503`.

Example healthy response:

```json
{
  "status": "ok",
  "service": "visual-search-api",
  "model_loaded": true,
  "redis_available": true,
  "device": "cuda"
}
```

Possible states include `ok`, `starting`, and `degraded`. The device depends on the local PyTorch configuration.

### `POST /api/v1/embed`

Validates an uploaded image and generates its CLIP embedding without querying the vector database.

Supported formats: JPEG, PNG, and WebP. Maximum image file size: 10 MiB. Maximum decoded image dimensions: 20,000,000 pixels.

```bash
curl -X POST "http://localhost:8000/api/v1/embed" \
  -F "file=@shoe.jpg"
```

Example response:

```json
{
  "status": "success",
  "message": "Image embedded successfully",
  "dimension": 512,
  "device": "cuda"
}
```

### `POST /api/v1/search`

Generates an embedding and searches PostgreSQL for similar dataset images.

| Parameter | Type | Constraint | Default |
|---|---|---|---:|
| `file` | File | JPEG, PNG, WebP; max 10 MiB | Required |
| `top_k` | Integer | 1–50 | 10 |

```bash
curl -X POST "http://localhost:8000/api/v1/search?top_k=10" \
  -F "file=@shoe.jpg"
```

Illustrative response shape:

```json
{
  "status": "success",
  "query": {
    "filename": "shoe.jpg",
    "embedding_dimension": 512
  },
  "total_results": 10,
  "results": [
    {
      "image_path": "Shoes/Sneakers and Athletic Shoes/Example/123.jpg",
      "category": "Shoes",
      "metadata": {
        "brand": "Example",
        "category": "Shoes",
        "subcategory": "Sneakers and Athletic Shoes"
      },
      "similarity": 0.86,
      "image_url": "/api/v1/images/Shoes/Sneakers%20and%20Athletic%20Shoes/Example/123.jpg"
    }
  ]
}
```

Actual results depend on the uploaded image and indexed dataset. Similarity values are cosine similarity scores, not probabilities.

### `GET /api/v1/images/{image_path:path}`

Serves an image from the local dataset. The route resolves the requested path and checks that it remains inside the configured dataset root, validates the file extension, and verifies that the file exists.

The `image_url` returned by search can be used by the frontend to load a result image.

## Retrieval implementation

### CLIP embeddings

`models/embedding.py` contains the CLIP image-embedding implementation. The API loads the model once during FastAPI lifespan startup rather than reloading it for every request. Embeddings are 512-dimensional and L2-normalised.

### PostgreSQL and pgvector

The retrieval module validates the embedding dimension and `top_k` range, converts the embedding to pgvector's `Vector` type, and uses parameterised SQL for nearest-neighbour retrieval.

Simplified query:

```sql
SELECT
    image_path,
    category,
    metadata,
    1 - (embedding <=> %s) AS similarity
FROM image_embeddings
ORDER BY embedding <=> %s
LIMIT %s;
```

In pgvector, `<=>` is the cosine-distance operator. `1 - distance` is returned as a cosine similarity value.

### HNSW index

Current index configuration:

```sql
CREATE INDEX image_embeddings_hnsw_idx
ON image_embeddings
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

ANALYZE image_embeddings;
```

The retrieval code currently applies a local `hnsw.ef_search` setting of `40`. These are the existing experimental settings; change them only through controlled benchmarks.

## Rate limiting and resource controls

The API uses Redis-backed Leaky Bucket rate limiting. Search and embedding endpoints have separate Redis buckets.

| Endpoint | Bucket capacity | Leak interval |
|---|---:|---:|
| `/api/v1/search` | 10 | 6 seconds per token |
| `/api/v1/embed` | 20 | 3 seconds per token |

The leak interval is the interval at which bucket occupancy decays; these values should not be interpreted as fixed-window quotas. The Redis operation uses a Lua script for atomic evaluation and Redis server time for consistent timing across workers.

- Requests rejected by the limiter receive HTTP `429` and a `Retry-After` header.
- Redis unavailable or uninitialised causes protected requests to fail closed with HTTP `503`.
- The client identity currently uses `Request.client.host`. When deploying behind a reverse proxy, configure trusted proxy handling; do not blindly trust arbitrary `X-Forwarded-For` values.

## Image upload protections

The upload pipeline currently enforces:

- JPEG, PNG, and WebP MIME-type allowlisting.
- A check that the actual decoded image format matches the declared MIME type.
- A 10 MiB per-image file-size limit.
- A 20,000,000-pixel dimension limit.
- Pillow image integrity verification before decoding for inference.
- Rejection of corrupted or unsupported image data.
- Conversion of successfully validated images to RGB before CLIP inference.

The dataset image-serving route also checks path containment, supported extensions, and file existence.

**Request-body limit note:** the per-image 10 MiB validation is implemented. A separate limit on the entire incoming multipart HTTP request body is still being evaluated and must be verified before claiming that oversized bodies are rejected before multipart parsing. Production deployment should also configure a request-body limit at the reverse proxy or ingress layer.

## CORS and browser access

The current local CORS policy is restricted to the Vite development origin:

```text
http://localhost:5173
```

Current policy:

- Allowed methods: `GET`, `POST`.
- Allowed request header: `Content-Type`.
- Browser credentials: disabled (`allow_credentials=False`).

CORS is a browser-enforced cross-origin policy, not authentication. It does not stop direct requests from command-line tools or other non-browser clients.

## Database state and persistence

PostgreSQL 16 and pgvector 0.8.7 are used. The extension can be checked with:

```sql
SELECT extversion
FROM pg_extension
WHERE extname = 'vector';
```

Previously completed integrity checks confirmed:

- 50,025 total records and 50,025 distinct image paths.
- Every embedding has 512 dimensions.
- No null embeddings, paths, or metadata.
- Database category counts match the source dataset.

The migration script is `database/migrate_embedding.py`. It uses batched parameterised inserts and `ON CONFLICT (image_path) DO NOTHING`. Inspect the database state and migration script before rerunning a full migration.

## Testing and verification

The automated test suite and `pytest.ini` are intentionally kept private and excluded from the public Git repository. This is a repository-publishing choice; the project documentation records the areas tested without publishing the individual test cases.

Recorded local verification runs (separate batches; counts overlap and must not be added together):

| Verification batch | Result |
|---|---:|
| Health, lifespan, rate-limiting, and API security regression | 17 passed |
| Day 11 image validation, database query safety, API error exposure, logging security, and API security batch | 25 passed |
| CORS policy tests | 6 passed |

Coverage includes image-format mismatch, corrupted images, unsupported MIME types, upload-size and pixel limits, decompression-bomb exception handling, path traversal, request schema validation, SQL parameterisation, database error exposure, safe request logging, Redis rate-limit behaviour, lifespan cleanup, health readiness, and CORS preflight behaviour.

The results above are local development test runs, not a published or independently reproducible test report. The full private test suite should be run again after subsequent code changes.

## Initial performance experiment

The initial benchmark compared exact PostgreSQL search with HNSW approximate search.

| Measurement | Recorded result |
|---|---:|
| Query embeddings | 20 |
| Repetitions per query | 3 |
| Exact PostgreSQL average latency | 138.535 ms |
| HNSW average latency | 3.563 ms |
| Average latency improvement | 38.88x |
| Mean Recall@10 against exact search | 99.50% |
| Mean overlap | 9.95 / 10 |

This was a small initial experiment, not a production performance guarantee. Recall@10 measures agreement with exact vector search; it does not measure human-rated visual relevance. A similarity score of `0.86` does not mean an 86% probability of a correct match.

## Security posture and known limitations

This is a local development prototype and should not be exposed publicly as-is.

Completed and locally tested work includes:

- Image MIME, file-format, corruption, size, and pixel-dimension validation.
- Dataset image path-containment checks and extension validation.
- Redis-backed endpoint-specific rate limiting with fail-closed behaviour.
- Redis and CLIP lifecycle cleanup during shutdown and startup failure.
- Readiness checks for CLIP and Redis.
- Parameterised retrieval queries and `top_k` validation.
- Generic API error responses for internal database failures.
- Request logging that uses route templates and avoids logging uploaded filenames or unmatched raw URL paths.
- Restricted local CORS policy.
- `.env` excluded from Git; `.env.example` is intended for safe placeholders.

Remaining limitations and hardening work:

- Whole-request/multipart body-size enforcement has not yet been fully verified.
- Concurrent upload and inference resource behaviour still needs broader testing.
- Image moderation and representative false-positive/false-negative evaluation are not documented as completed features.
- Human-rated retrieval quality has not yet been evaluated systematically.
- The initial performance benchmark is small.
- The API currently opens a PostgreSQL connection per retrieval; connection pooling has not been implemented.
- Authentication and user-level access control are not implemented.
- Production monitoring, deployment hardening, and public deployment are not complete.
- Trusted proxy configuration must be addressed before deployment behind a reverse proxy.
- Dataset licensing and usage terms should be reviewed before public deployment or redistribution.

## Roadmap

### Current phase — Resource and deployment hardening

- Complete request-body size enforcement and test behaviour with and without `Content-Length`.
- Review concurrent upload, temporary-file, memory, and inference resource consumption.
- Complete access-control and secrets-management checks.
- Run the private regression suite after resource-control changes.

### Retrieval quality and performance

- Build a repeatable evaluation query set.
- Inspect Top-5 and Top-10 results across footwear categories.
- Collect human relevance judgements.
- Benchmark end-to-end API latency.
- Evaluate HNSW settings through controlled experiments.

### Frontend refinement

- Continue the planned orange/black and frosted-glass dashboard redesign.
- Improve responsive layout and interaction states.
- Add image-loading fallbacks and clearer error states.
- Refine result presentation and category filtering where supported by the API.

### Containerisation and portfolio readiness

- Create backend and frontend Dockerfiles.
- Improve Docker Compose configuration and health checks.
- Document environment variables, database initialisation, and persistence.
- Complete architecture, data-flow, API, dataset, model, and benchmark documentation.
- Review repository hygiene and prepare a reproducible demonstration.

### Future direction — Product catalogue integration

Retailer buying links are a possible future extension, not part of the current implementation. UT Zappos50K is an image retrieval dataset, not a live product catalogue. This feature would require a separate product catalogue, product-to-image matching, reliable retailer data, and link verification.

## Development notes

- Keep `.env` out of Git.
- Keep the full test suite and `pytest.ini` private according to the current repository policy; document coverage and results without publishing the test implementation.
- Do not regenerate the full embedding index unless intentionally rebuilding it.
- Preserve the existing `visual_search_data` Docker volume; do not remove it during routine cleanup.
- Keep Visual Search on CLIP + PostgreSQL + pgvector + HNSW.
- Do not interpret cosine similarity as a probability.
- Do not claim human relevance based only on ANN recall.
- Do not claim whole-request body protection until its middleware/server-layer behaviour has been tested.

## Acknowledgements

- UT Zappos50K footwear dataset.
- OpenAI CLIP ViT-B/32 model (`openai/clip-vit-base-patch32`).
- Hugging Face Transformers.
- PostgreSQL and pgvector.
- FastAPI, Starlette, Redis, and React ecosystems.

