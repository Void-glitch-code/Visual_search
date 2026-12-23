# Visual Search
### A CLIP-powered visual similarity search engine for footwear

Visual Search turns an image into a query. Upload a footwear photograph and retrieve visually similar items from a **50,025-image UT Zappos50K dataset** using deep visual embeddings and approximate nearest-neighbour search.

Built with **PyTorch · CLIP · FastAPI · PostgreSQL · pgvector · HNSW · Redis**.

> **Project status — Active development**
>
> The core image-embedding and database retrieval pipeline is implemented. Backend security controls, rate limiting, request validation, Docker services and regression tests have been exercised locally. Retrieval-quality evaluation and semantic upload validation are in progress. The project is a local development prototype, not a production-hosted service.

---

## Why this project?

Traditional catalogue search often depends on text labels, keywords or manually assigned attributes. Visual Search explores a different interaction: **find similar footwear by showing the system an image**.

The system uses CLIP to encode the visual content of an uploaded image into a normalised vector. PostgreSQL with pgvector then searches the indexed dataset for the nearest vectors using cosine distance.

The goal is a practical, end-to-end image retrieval system—not an e-commerce storefront.

## How it works

```text
       User uploads a footwear image
                    |
                    v
          FastAPI upload endpoint
                    |
          Validate file and image
                    |
                    v
             CLIP ViT-B/32
          512-dimensional vector
                    |
                    v
        PostgreSQL 16 + pgvector
                    |
             HNSW index
          cosine nearest neighbours
                    |
                    v
          Ranked image results
                    |
                    v
          Dataset image endpoint
```

1. The client submits an image to the FastAPI API.
2. The backend checks the upload type, actual image format, integrity, file size and dimensions.
3. CLIP ViT-B/32 generates a 512-dimensional, L2-normalised embedding.
4. pgvector retrieves the nearest indexed embeddings using cosine distance and an HNSW index.
5. The API returns image paths, metadata, similarity scores and image URLs.
6. The client can display the ranked results.

Redis provides shared rate limiting for protected API endpoints. If Redis is unavailable, those endpoints fail closed rather than silently bypassing the limiter.

## Technology stack

| Area | Technologies |
|---|---|
| ML model | CLIP ViT-B/32 — `openai/clip-vit-base-patch32` |
| ML runtime | PyTorch, Hugging Face Transformers |
| Embeddings | NumPy, 512-dimensional normalised float32 vectors |
| Backend | Python 3.10, FastAPI, Uvicorn |
| Image handling | Pillow |
| Vector database | PostgreSQL 16, pgvector 0.8.7 |
| Similarity search | Cosine distance, HNSW |
| Rate limiting | Redis 7, Lua, Leaky Bucket algorithm |
| Frontend | React, Vite, JavaScript, CSS |
| Local infrastructure | Docker Desktop / Docker Engine |

## Dataset and vector index

The project uses the **UT Zappos50K footwear dataset**.

| Category | Images |
|---|---:|
| Shoes | 30,169 |
| Boots | 12,832 |
| Sandals | 5,741 |
| Slippers | 1,283 |
| **Total** | **50,025** |

The full embedding matrix contains **50,025 vectors**, each with 512 dimensions. Vectors are stored as float32 and L2-normalised before indexing.

The full dataset and generated embedding artifacts are local assets; they are not committed to the repository. The API currently serves source images from:

```text
Image&Data/dataset/dataset/
```

The full index has already been generated and migrated to PostgreSQL. Do not rebuild or migrate it during normal application startup.

## Retrieval performance

A controlled local experiment compared exact PostgreSQL search with HNSW approximate search using the same 100 query embeddings.

| Method | Mean query latency | Recall@10 | Relative speed |
|---|---:|---:|---:|
| Exact PostgreSQL | 112.474 ms | 100% reference | 1.00× |
| HNSW, `ef_search=40` | 1.095 ms | 99.90% | 102.71× |
| **HNSW, `ef_search=80`** | **1.453 ms** | **100.00%** | **77.41×** |
| HNSW, `ef_search=120` | 1.906 ms | 100.00% | 59.02× |
| HNSW, `ef_search=200` | 2.884 ms | 100.00% | 38.99× |

**Current retrieval setting: `hnsw.ef_search=80`.**

This setting was selected from the 100-query experiment because it achieved 100% observed Recall@10 while remaining substantially faster than exact search. The result is specific to this dataset, database state and benchmark sample; it is not a production latency guarantee.

Recall@10 measures overlap with exact vector-search results. It does **not** establish that a person would judge every returned image visually relevant. Cosine similarity scores are similarity measurements, not probabilities.

## Backend capabilities

### Image embedding — `POST /api/v1/embed`

Validates an uploaded image and returns its CLIP embedding dimension and inference device. It does not query the vector database.

### Similarity search — `POST /api/v1/search`

Embeds an uploaded image and returns the nearest dataset images.

| Parameter | Type | Constraint | Default |
|---|---|---|---:|
| `file` | Upload | JPEG, PNG or WebP; maximum 10 MiB | Required |
| `top_k` | Integer | 1–50 | 10 |

Example:

```bash
curl -X POST "http://localhost:8000/api/v1/search?top_k=10" \
  -F "file=@shoe.jpg"
```

The response contains the ranked image paths, category, metadata, cosine similarity and an API image URL.

### Health — `GET /health`

Checks that the CLIP model is loaded and Redis responds to `PING`. Returns HTTP 200 when the required dependencies are available and HTTP 503 otherwise.

### Dataset image serving — `GET /api/v1/images/{image_path:path}`

Serves an indexed dataset image after resolving and checking the requested path against the configured dataset root. Supported extensions and file existence are also checked.

Interactive API documentation is available at `/docs`.

## Security and reliability

The backend includes the following controls, exercised through the private local regression suite:

- JPEG, PNG and WebP allowlisting.
- Verification that the decoded image format matches the declared MIME type.
- A 10 MiB image-file limit and an 11 MiB whole-request body limit.
- A 20-million-pixel image-dimension limit.
- Corrupt-image and decompression-bomb rejection.
- Path-containment checks for dataset image serving.
- Parameterised SQL queries and `top_k` validation.
- Redis-backed Leaky Bucket rate limiting with separate search and embedding buckets.
- Fail-closed behaviour when Redis is unavailable.
- Restricted local CORS policy.
- Generic API error responses that avoid exposing internal database exceptions.
- Request logging designed to avoid recording uploaded filenames and unmatched raw URL paths.
- Startup and shutdown lifecycle handling for Redis and the CLIP model.

Current rate-limit settings:

| Endpoint | Bucket capacity | Leak interval |
|---|---:|---:|
| `/api/v1/search` | 10 | 6 seconds per token |
| `/api/v1/embed` | 20 | 3 seconds per token |

The leak interval describes bucket recovery; it is not a fixed-window quota. Rate limiting uses a Redis Lua script for atomic operations and Redis server time.

## Local development

### Prerequisites

- Python 3.10
- Node.js and npm compatible with the installed Vite version
- Docker Desktop with WSL2 on Windows, or Docker Engine
- Local UT Zappos50K dataset files
- Populated PostgreSQL vector table
- NVIDIA GPU with a compatible PyTorch/CUDA setup for GPU inference (CPU inference may work but will be slower)

### 1. Configure environment variables

Create a local `.env` file in the repository root. Never commit real credentials.

```dotenv
DB_HOST=localhost
DB_PORT=5433
DB_NAME=visual_search
DB_USER=visual
DB_PASSWORD=replace_with_your_local_password
REDIS_URL=redis://localhost:6379/0
```

Use `.env.example` as the safe template. Operating-system environment variables take precedence over `.env` values in the current configuration.

### 2. Start PostgreSQL and Redis

From the repository root:

```powershell
docker compose up -d db redis
docker compose ps
```

Check PostgreSQL:

```powershell
docker exec -it visual-search-db pg_isready -U visual -d visual_search
```

Check Redis:

```powershell
docker exec -it visual-search-redis redis-cli ping
```

The current local configuration exposes PostgreSQL on `127.0.0.1:5433` and Redis on `127.0.0.1:6379`.

**Persistence warning:** PostgreSQL uses the existing external Docker volume `visual_search_data`. Do not run `docker compose down -v`, remove that volume, or reset the database during routine development. The current Redis container uses an existing Docker-managed anonymous persistence volume; preserve it when changing the Compose configuration.

### 3. Start the FastAPI backend

In PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Backend:

```text
http://localhost:8000
```

API docs:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/health
```

The application loads CLIP during FastAPI lifespan startup and initialises Redis. Redis connection failure prevents normal startup.

### 4. Start the frontend

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite normally serves the frontend at:

```text
http://localhost:5173
```

Configure the frontend API base URL to point to `http://localhost:8000` for local development.

## Repository structure

Representative project layout:

```text
Visual_search/
├── database/
│   ├── config.py
│   ├── connections.py
│   ├── redis_client.py
│   ├── retrieval.py
│   └── migrate_embedding.py
├── frontend/
├── Image&Data/
│   ├── dataset/
│   │   └── dataset/
│   └── validation/
├── models/
│   ├── embedding.py
│   └── similarity.py
├── security/
│   └── algorithms/
│       └── leaky_bucket.py
├── validation/
│   ├── data_collector/
│   ├── auto_review.py
│   ├── duplicate_detector.py
│   ├── image_quality.py
│   ├── prompts.py
│   └── semantic_validator.py
├── src/
├── tests/                  # Private local test suite; gitignored
├── .env                    # Local secrets; gitignored
├── .env.example
├── compose.yaml
├── main.py
├── requirements.txt
└── README.md
```

Large dataset files, generated embeddings, local configuration, virtual environments and the private test suite are intentionally excluded from version control.

## Testing and verification

The private local regression suite currently contains **73 tests**. The latest recorded run completed with:

```text
73 passed, 2 warnings in 78.00s
```

The suite exercises rate limiting, API security, image validation, database query safety, CORS, lifecycle handling, logging security, request-body limits, embedding behaviour and retrieval utilities.

Two non-blocking dependency deprecation warnings were reported by the latest run:

- OpenTelemetry logging API deprecation.
- Starlette `TestClient` / httpx deprecation.

The tests and `pytest.ini` are intentionally excluded from the public repository under the current repository policy. These results are local development verification, not an independently reproducible public test report.

## Current development focus

The project is being developed in phases.

| Phase | Focus | Status |
|---|---|---|
| Week 1 | Core infrastructure and data indexing | Complete |
| Week 2 | Backend hardening, security and regression testing | Complete |
| Week 3 | Retrieval evaluation and semantic upload validation | In progress |
| Week 4 | Frontend refinement | Planned |
| Week 5 | Containerisation and deployment | Planned |
| Week 6 | Documentation and portfolio readiness | Planned |

### Current Week 3 work

- Evaluate retrieval quality and benchmark HNSW settings.
- Build a labelled footwear/non-footwear validation dataset.
- Validate image quality and identify near-duplicates.
- Calibrate CLIP semantic classification thresholds using held-out data.
- Integrate semantic upload validation into the API after calibration.
- Test valid footwear, unrelated images, mixed-object images and invalid uploads.

The semantic review pipeline currently operates as a separate dataset-review workflow. Its thresholds are not calibrated, and semantic validation is **not yet an API upload gate**. Automatic approval and rejection remain disabled until evaluation supports safe thresholds.

## Known limitations and next steps

- Human-rated retrieval relevance needs a broader, repeatable evaluation.
- Semantic upload validation still requires dataset calibration and API integration.
- The current benchmark is a local experiment, not a production service-level guarantee.
- Authentication and user-level access control are not implemented.
- Connection pooling, production monitoring and deployment hardening remain future work.
- Trusted proxy configuration is required before deployment behind a reverse proxy.
- Dataset licensing and redistribution terms should be reviewed before public deployment.
- Retailer links, prices, carts and purchasing are not implemented. UT Zappos50K is an image dataset, not a live product catalogue.

## Engineering principles

- Keep the retrieval pipeline measurable: compare approximate search against exact search.
- Treat similarity as a ranking signal, not a probability.
- Keep model inference separate from database retrieval responsibilities.
- Preserve the existing indexed dataset; do not rebuild it during routine startup.
- Keep secrets and private test implementation out of Git.
- Do not claim semantic relevance or production readiness without evaluation evidence.

## Acknowledgements

- UT Zappos50K footwear dataset
- OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`)
- Hugging Face Transformers
- PyTorch
- PostgreSQL and pgvector
- FastAPI and Starlette
- Redis
- React and Vite
