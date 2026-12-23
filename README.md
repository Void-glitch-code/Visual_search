<div align="center">

# Visual Search

**A CLIP-powered visual similarity search engine for footwear**

Upload a photograph. Get back visually similar footwear from 50,025 indexed images.

![Status](https://img.shields.io/badge/status-active%20development-yellow)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=black)

</div>

> [!NOTE]
> **Development prototype:** this project currently runs locally and is not a production-hosted service. The retrieval pipeline and backend hardening are implemented; retrieval-quality evaluation and semantic upload validation remain in progress.

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset and Indexing](#dataset-and-indexing)
- [Performance](#performance)
- [API Reference](#api-reference)
- [Security and Reliability](#security-and-reliability)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Project Status and Limitations](#project-status-and-limitations)

## Overview

Traditional catalogue search depends on text labels, keywords or manually assigned attributes. Visual Search lets you **find similar footwear by showing the system an image**.

CLIP encodes each image into a normalised vector, and PostgreSQL with pgvector returns the nearest indexed vectors by cosine distance. The goal is a practical, end-to-end image retrieval system, not an e-commerce storefront.

| Area | Technologies |
|---|---|
| Model | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) |
| ML runtime | PyTorch, Hugging Face Transformers, NumPy |
| Backend | Python 3.10, FastAPI, Uvicorn, Pillow |
| Vector database | PostgreSQL 16, pgvector 0.8.7, HNSW |
| Rate limiting | Redis 7, Lua, Leaky Bucket |
| Frontend | React, Vite, JavaScript, CSS |
| Infrastructure | Docker Desktop / Docker Engine |

## Architecture

### System overview

```mermaid
flowchart LR
    User([User]) --> UI[React + Vite client]
    UI -->|HTTP| API[FastAPI backend]

    subgraph Backend
        API --> Val[Upload validation]
        Val --> CLIP[CLIP ViT-B/32]
    end

    API <-->|rate limiting| Redis[(Redis 7)]
    CLIP -->|512-dimensional query vector| DB[(PostgreSQL 16<br/>pgvector + HNSW)]
    DB -->|ranked matches| API
    API -->|matched image paths| Data[/Dataset on disk/]
```

### Search request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI
    participant R as Redis
    participant M as CLIP
    participant D as pgvector

    C->>A: POST /api/v1/search
    A->>R: Check rate limit
    alt Limit exceeded or Redis unavailable
        A-->>C: Request rejected
    else Allowed
        A->>A: Validate type, format, size, dimensions
        A->>M: Decoded image
        M-->>A: L2-normalised 512-d embedding
        A->>D: Cosine nearest-neighbour query
        D-->>A: Top-k matches
        A-->>C: Paths, metadata, scores, image URLs
end
```

## Dataset and Indexing

The project uses the **UT Zappos50K** footwear dataset.

| Category | Images |
|---|---:|
| Shoes | 30,169 |
| Boots | 12,832 |
| Sandals | 5,741 |
| Slippers | 1,283 |
| **Total** | **50,025** |

```mermaid
flowchart LR
    A[/UT Zappos50K<br/>50,025 images/] --> B[CLIP ViT-B/32]
    B --> C[L2-normalised<br/>float32 vectors]
    C --> D[Migration to<br/>PostgreSQL]
    D --> E[(HNSW index<br/>cosine distance)]
```

Images and embedding artifacts are local assets and are not committed to the repository. The API serves source images from `Image&Data/dataset/dataset/`.

> [!IMPORTANT]
> The full index has already been generated and migrated. Do not rebuild or migrate it during normal application startup.

## Performance

Exact PostgreSQL search was compared with HNSW approximate search in a local experiment using the same 100 query embeddings.

| Method | Mean query latency | Recall@10 | Relative speed |
|---|---:|---:|---:|
| Exact PostgreSQL | 112.474 ms | 100% (reference) | 1.00× |
| HNSW, `ef_search=40` | 1.095 ms | 99.90% | 102.71× |
| **HNSW, `ef_search=80`** | **1.453 ms** | **100.00%** | **77.41×** |
| HNSW, `ef_search=120` | 1.906 ms | 100.00% | 59.02× |
| HNSW, `ef_search=200` | 2.884 ms | 100.00% | 38.99× |

```mermaid
xychart-beta
    title "HNSW mean query latency (ms)"
    x-axis "ef_search" [40, 80, 120, 200]
    y-axis "Latency (ms)" 0 --> 3.5
    bar [1.095, 1.453, 1.906, 2.884]
```

**Selected setting: `hnsw.ef_search=80`.** It achieved 100% observed Recall@10 while remaining much faster than exact search.

These results are specific to this dataset, database state and query sample, and are not a production latency guarantee. Recall@10 measures overlap with exact vector search, not human-judged relevance. Cosine similarity scores are not probabilities.

## API Reference

Interactive documentation is available at `/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/search` | Return the images most similar to an upload |
| `POST` | `/api/v1/embed` | Return the embedding dimension and inference device (no database query) |
| `GET` | `/api/v1/images/{image_path:path}` | Serve an indexed dataset image |
| `GET` | `/health` | `200` if CLIP is loaded and Redis answers `PING`, otherwise `503` |

### Search parameters

| Parameter | Type | Constraint | Default |
|---|---|---|---:|
| `file` | Upload | JPEG, PNG or WebP, maximum 10 MiB | Required |
| `top_k` | Integer | 1–50 | 10 |

```bash
curl -X POST "http://localhost:8000/api/v1/search?top_k=10" \
  -F "file=@shoe.jpg"
```

The response contains ranked image paths, category, metadata, cosine similarity and an API image URL.

## Security and Reliability

| Layer | Controls |
|---|---|
| Upload validation | JPEG/PNG/WebP allowlist, decoded format must match declared MIME type, corrupt-image and decompression-bomb rejection |
| Size limits | 10 MiB image, 11 MiB request body, 20 million pixels |
| Data access | Parameterised SQL, `top_k` validation, path-containment, extension and existence checks for images |
| Abuse protection | Redis-backed Leaky Bucket with separate search and embedding buckets |
| Failure handling | Protected endpoints fail closed if Redis is unavailable |
| Information exposure | Restricted local CORS, generic error responses, logs avoid uploaded filenames and unmatched raw paths |
| Lifecycle | Managed startup and shutdown for Redis and CLIP |

| Endpoint | Bucket capacity | Leak interval |
|---|---:|---:|
| `/api/v1/search` | 10 | 6 s per token |
| `/api/v1/embed` | 20 | 3 s per token |

The leak interval describes bucket recovery, not a fixed-window quota. A Redis Lua script keeps updates atomic and uses Redis server time.

## Getting Started

### Prerequisites

- Python 3.10
- Node.js and npm compatible with the installed Vite version
- Docker Desktop with WSL2 (Windows) or Docker Engine
- Local UT Zappos50K dataset files and a populated PostgreSQL vector table
- Optional: NVIDIA GPU with compatible PyTorch/CUDA (CPU inference may work but is slower)

### 1. Configure the environment

Create `.env` in the repository root, using `.env.example` as the template. Never commit real credentials. Operating-system variables take precedence over `.env` values.

```dotenv
DB_HOST=localhost
DB_PORT=5433
DB_NAME=visual_search
DB_USER=visual
DB_PASSWORD=replace_with_your_local_password
REDIS_URL=redis://localhost:6379/0
```

### 2. Start PostgreSQL and Redis

```powershell
docker compose up -d db redis
docker compose ps

docker exec -it visual-search-db pg_isready -U visual -d visual_search
docker exec -it visual-search-redis redis-cli ping
```

PostgreSQL listens on `127.0.0.1:5433` and Redis on `127.0.0.1:6379`.

> [!WARNING]
> PostgreSQL uses the external Docker volume `visual_search_data`. Do not run `docker compose down -v`, remove this volume or reset the database during routine development. Redis uses an existing anonymous volume; preserve it when changing the Compose configuration.

### 3. Start the backend

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

| Service | URL |
|---|---|
| API | `http://localhost:8000` |
| API docs | `http://localhost:8000/docs` |
| Health check | `http://localhost:8000/health` |

CLIP loads and Redis initialises at startup. A Redis connection failure prevents normal startup.

### 4. Start the frontend

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

The client runs at `http://localhost:5173`. Configure the frontend's API base URL as `http://localhost:8000` using the environment-variable name expected by the Vite application.

## Project Structure

```text
Visual_search/
├── database/              # Config, connections, retrieval, migration
│   ├── config.py
│   ├── connections.py
│   ├── redis_client.py
│   ├── retrieval.py
│   └── migrate_embedding.py
├── models/                # Embedding and similarity
│   ├── embedding.py
│   └── similarity.py
├── security/algorithms/   # Leaky Bucket rate limiter
│   └── leaky_bucket.py
├── validation/            # Dataset review workflow
│   ├── data_collector/
│   ├── auto_review.py
│   ├── duplicate_detector.py
│   ├── image_quality.py
│   ├── prompts.py
│   └── semantic_validator.py
├── frontend/              # React + Vite client
├── Image&Data/            # Local dataset and validation data
├── src/
├── tests/                 # Private test suite (gitignored)
├── .env.example
├── compose.yaml
├── main.py
├── requirements.txt
└── README.md
```

Datasets, embeddings, local configuration, virtual environments and tests are excluded from version control.

## Testing

The latest recorded run of the private regression suite:

```text
73 passed, 2 warnings in 78.00s
```

It covers rate limiting, API security, image validation, query safety, CORS, lifecycle handling, logging, request-body limits, embeddings and retrieval utilities. The two warnings are non-blocking deprecations (OpenTelemetry logging API and Starlette `TestClient` / httpx).

The tests and `pytest.ini` are not published, so these results are local verification rather than a publicly reproducible report.

## Project Status and Limitations

| Component | Status |
|---|---|
| Core infrastructure and data indexing | ✅ Complete |
| Backend hardening, security and regression tests | ✅ Complete |
| Retrieval evaluation and semantic upload validation | 🔄 In progress |

### Semantic validation

Semantic review currently runs as a separate dataset-review workflow. It is **not yet an API upload gate**, and automatic approval and rejection stay disabled until evaluation supports safe thresholds.

```mermaid
flowchart LR
    A[Build labelled<br/>validation set] --> B[Check quality and<br/>near-duplicates]
    B --> C[Calibrate thresholds<br/>on held-out data]
    C --> D[Integrate into API]
    D --> E[Test valid, unrelated,<br/>mixed and invalid uploads]
```

### Known limitations

- Human-rated retrieval relevance needs a broader, repeatable evaluation.
- Authentication and user-level access control are not implemented.
- Connection pooling, production monitoring and deployment hardening are pending.
- Trusted proxy configuration is required before deploying behind a reverse proxy.
- Dataset licensing and redistribution terms need review before public deployment.
- Retailer links, prices, carts and purchasing are not implemented. UT Zappos50K is an image dataset, not a live product catalogue.

## Acknowledgements

[UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) · [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32) · Hugging Face Transformers · PyTorch · PostgreSQL and pgvector · FastAPI and Starlette · Redis · React and Vite
