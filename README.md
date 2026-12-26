<div align="center">

# Visual Search

### Find footwear by showing it what you're looking for.

Upload a photograph. Get back visually similar footwear from 50,025 indexed images.

![Status](https://img.shields.io/badge/status-active%20development-yellow)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=black)
<div/>
Visual Search is an image-based product-discovery prototype. Instead of describing a shoe with keywords, a user uploads a reference image and discovers visually similar footwear from a collection of **50,025 product images**.

The project explores a simple idea:

> **Don't describe the product. Show it.**

Built with **PyTorch · CLIP · FastAPI · PostgreSQL · pgvector · HNSW · Redis · React**.

<p align="center">
  <strong>Image in → visual matches out</strong>
</p>

---

## The problem

Imagine seeing a pair of trainers online and wanting to find the same design—or something similar.

You might not know its brand, model, product name, or the right words to describe its shape and styling. Traditional catalogue search often starts with a text query. Visual Search explores the alternative: use the image itself as the query.

The goal is to reproduce the core experience of visual product discovery found in tools such as visual search and image-led shopping discovery: upload a reference, then browse visually similar items.

This is a **visual retrieval system**, not a live e-commerce catalogue. It does not provide retailer inventory, prices, purchasing, or verified product links.

## What it does

- Accepts a footwear image as a search query.
- Checks the uploaded file and image before inference.
- Uses CLIP ViT-B/32 to create a 512-dimensional image embedding.
- Searches a precomputed footwear-image index using cosine distance.
- Returns ranked image matches with category, metadata and similarity scores.
- Applies an artwork-aware semantic relevance gate to the search endpoint.
- Provides a responsive React interface for uploading images and inspecting results.

## Product workflow

```mermaid
flowchart TD
    A[User uploads a reference image] --> B[React frontend]
    B --> C[FastAPI search endpoint]
    C --> D[File and image validation]
    D --> E[CLIP ViT-B/32 image encoder]
    E --> F[512-dimensional normalised embedding]
    F --> G[Semantic relevance check]
    G -->|Rejected: margin <= 0| H[HTTP 422 response]
    G -->|Accepted by current heuristic| I[PostgreSQL + pgvector]
    I --> J[HNSW cosine nearest-neighbour search]
    J --> K[Ranked footwear matches]
    K --> L[React results gallery]
```

The semantic gate is a conservative, experimental heuristic—not a guarantee that every accepted image is footwear. See [Semantic validation](#semantic-validation) for its current behaviour and limitations.

## Interface

The frontend is built with React and Vite. It provides:

- Drag-and-drop and file-picker upload.
- Image preview and file validation.
- Top-K result selection.
- Loading, empty, connection-error and validation-rejection states.
- Responsive result cards with metadata and similarity scores.

> Add current application screenshots here once captured from the running frontend. Avoid using mock product results as screenshots of actual system output.

## Architecture

| Layer | Responsibility | Main components |
|---|---|---|
| Frontend | Image input and ranked-result presentation | React, Vite, Axios |
| API | Request handling, validation and orchestration | FastAPI, Uvicorn |
| Image encoder | Image-to-vector representation | CLIP ViT-B/32, PyTorch |
| Semantic validation | Footwear relevance heuristic | CLIP text/image similarity |
| Vector storage | Persisted image embeddings | PostgreSQL 16, pgvector |
| Approximate retrieval | Efficient nearest-neighbour search | HNSW, cosine distance |
| Rate limiting | Shared API request limiting | Redis 7, Lua, Leaky Bucket |
| Infrastructure | Local services and reproducible environment | Docker Compose |

### Retrieval pipeline

1. The frontend submits an image to `POST /api/v1/search`.
2. The API validates the upload type, decoded image format, integrity, file size and dimensions.
3. CLIP ViT-B/32 generates a 512-dimensional, L2-normalised image embedding.
4. The semantic validator compares the image embedding against cached text-prompt embeddings.
5. If the current semantic gate rejects the image, the API returns HTTP 422 before retrieval.
6. Otherwise, PostgreSQL/pgvector searches the stored vectors using cosine distance and an HNSW index.
7. The API returns ranked matches, metadata, similarity values and image URLs.
8. The frontend renders the results.

Redis provides shared rate limiting for protected API endpoints. The current application is designed to fail closed when Redis is unavailable.

## Dataset and index

The project uses the **UT Zappos50K footwear dataset**.

| Category | Images |
|---|---:|
| Shoes | 30,169 |
| Boots | 12,832 |
| Sandals | 5,741 |
| Slippers | 1,283 |
| **Total** | **50,025** |

The indexed representation contains 50,025 vectors of 512 dimensions, stored as normalised `float32` embeddings.

The full dataset and generated embedding artifacts are local assets and are not included in this repository. The API serves source images from:

```text
Image&Data/dataset/dataset/
```

The full index has already been generated and migrated to PostgreSQL. Normal application startup should not rebuild or remigrate the index.

## Retrieval performance

A local benchmark compared exact PostgreSQL search with HNSW approximate search using the same 100 query embeddings.

| Method | Mean query latency | Recall@10 | Relative speed |
|---|---:|---:|---:|
| Exact PostgreSQL | 112.474 ms | 100% reference | 1.00× |
| HNSW, `ef_search=40` | 1.095 ms | 99.90% | 102.71× |
| **HNSW, `ef_search=80`** | **1.453 ms** | **100.00%** | **77.41×** |
| HNSW, `ef_search=120` | 1.906 ms | 100.00% | 59.02× |
| HNSW, `ef_search=200` | 2.884 ms | 100.00% | 38.99× |

**Selected setting: `hnsw.ef_search=80`.**

This setting achieved 100% observed Recall@10 in the 100-query experiment while remaining substantially faster than exact search.

Important interpretation:

- Recall@10 measures overlap with exact vector-search results.
- It does not measure human-perceived product relevance.
- The benchmark is specific to the dataset, database state and query sample.
- These measurements are not production latency or throughput guarantees.
- Cosine similarity is a ranking signal, not a probability that two products are identical.

## Semantic validation

The search API includes a CLIP-based semantic relevance check intended to reject clearly unrelated image queries before database retrieval.

The prompt groups cover footwear-related content and non-footwear content, including people, objects, scenes, food/animals and artwork/graphics. The artwork group was added after an unrelated manga-cover image exposed a weakness in the earlier prompt set.

### Current search gate

The current `/api/v1/search` implementation uses the margin:

```text
margin = footwear_score - non_footwear_score
```

The current rule rejects a query when:

```text
margin <= 0
```

A rejected query receives HTTP 422. Queries with a positive margin continue to vector retrieval.

### What has been smoke-tested

The latest recorded manual checks included:

| Input | Observed outcome |
|---|---|
| Manga artwork / cover | Rejected with HTTP 422 |
| Unrelated person image | Rejected with HTTP 422 |
| Footwear reference image | Search completed with HTTP 200 |

These are targeted smoke tests, not a broad accuracy evaluation.

### Important limitations

- The current margin gate is a heuristic and is not a calibrated production classifier.
- A positive margin does not prove that an image contains footwear.
- The prompt set changed when the artwork group was added. Earlier calibration and test metrics therefore do **not** validate the current prompt configuration.
- The earlier labelled-set calibration is retained as historical baseline work, not as evidence of the current gate's accuracy.
- Broader evaluation on a fresh, representative labelled dataset is still required.
- Explicit or unsafe-content moderation is a separate problem; footwear relevance checking should not be presented as a safety classifier.

## API

Interactive API documentation is available at `/docs` when the backend is running.

| Endpoint | Purpose |
|---|---|
| `GET /` | Root/service information |
| `GET /health` | Dependency and application health |
| `POST /api/v1/embed` | Validate and encode an uploaded image |
| `POST /api/v1/search` | Validate, encode and retrieve similar images |
| `GET /api/v1/images/{image_path:path}` | Serve an indexed dataset image |

### Search request

`POST /api/v1/search`

| Parameter | Type | Constraint | Default |
|---|---|---|---:|
| `file` | Multipart upload | JPEG, PNG or WebP; maximum 10 MiB | Required |
| `top_k` | Query integer | 1–50 | 10 |

Example:

```bash
curl -X POST "http://localhost:8000/api/v1/search?top_k=10" \
  -F "file=@shoe.jpg"
```

A successful response contains ranked results with image paths, category, metadata, similarity values and image URLs. An image rejected by the semantic gate returns HTTP 422.

## Security and reliability

The backend includes the following controls:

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
- Startup and shutdown lifecycle handling for the CLIP model and Redis.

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
- A compatible PyTorch/CUDA setup for GPU inference; CPU inference may work but will be slower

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

**Persistence warning:** PostgreSQL uses the existing Docker volume `visual_search_data`. Do not run `docker compose down -v`, remove that volume, or reset the database during routine development. Preserve the existing Redis persistence volume when changing the Compose configuration.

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

API documentation:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/health
```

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

The current frontend development configuration points to `http://127.0.0.1:8000`. Update its API base URL if your backend is hosted elsewhere.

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
│   ├── src/
│   └── package.json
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

The backend hardening phase previously recorded a private regression run of:

```text
73 passed, 2 warnings
```

That run covered rate limiting, API security, image validation, database query safety, CORS, lifecycle handling, logging security, request-body limits, embedding behaviour and retrieval utilities.

The test suite and `pytest.ini` are intentionally excluded from the public repository under the current repository policy. The 73-test result is a historical local verification record; rerun the full suite after subsequent code changes before treating it as the current revision's test result.

The frontend has since been manually checked by the project owner for responsive behaviour, REST API integration and error handling.

## Project status

| Phase | Focus | Status |
|---|---|---|
| Week 1 | Core infrastructure and data indexing | Complete |
| Week 2 | Backend hardening, security and regression testing | Complete |
| Week 3 | Retrieval evaluation and semantic validation | Complete — current semantic gate remains experimental |
| Week 4 | Frontend redesign and API integration | Complete |
| Week 5 | Docker deployment readiness and controlled MediaPipe experiment | Next |
| Week 6 | Documentation, final evaluation and portfolio readiness | Planned |


## Known limitations

- The system is a local development prototype, not a publicly hosted production service.
- Human-rated retrieval relevance needs a broader and repeatable evaluation.
- The current semantic gate is heuristic and requires fresh evaluation after prompt changes.
- Authentication and user-level access control are not implemented.
- Production monitoring and deployment hardening remain incomplete.
- Trusted proxy configuration must be addressed before deployment behind a reverse proxy.
- Dataset licensing and redistribution terms should be reviewed before public deployment.
- The dataset is not a live product catalogue; retailer links, prices, carts and purchasing are not implemented.

## Engineering principles

- Treat the product problem as visual discovery, not text search.
- Keep retrieval measurable by comparing approximate search against exact search.
- Treat cosine similarity as a ranking signal, not a probability.
- Keep model inference, semantic validation and database retrieval as distinct responsibilities.
- Preserve the indexed dataset; do not rebuild it during routine startup.
- Keep secrets and private test implementation out of Git.
- Do not claim accuracy, generalisation or production readiness without appropriate evidence.
- Keep experimental components out of the production path until results justify their inclusion.


## Acknowledgements

[UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) · [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32) · Hugging Face Transformers · PyTorch · PostgreSQL and pgvector · FastAPI and Starlette · Redis · React and Vite
