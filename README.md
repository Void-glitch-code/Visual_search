# Visual Search System
<img width="846" height="629" alt="PutKLtuzrDe0HcFm03ewYtgbWdEV8J-XDJMmOqe5_KXO_XeMxY70djsFWoY6d0hdd8dCGFvyvIE47USNUdUNHVbtGcdZbfB5FbDve_yrHByRTMZkUAf5_bXf53lOpxF46Rjq2Q1lRhvhDBnPW-f9wURwu20CGgZPCXc4Autj0r-RsUdPMlDS7bC7_F0RGzPD" src="https://github.com/user-attachments/assets/2bb1ad95-52ea-468c-9d8e-1a41217f0356" />


A CLIP-powered visual similarity search engine for footwear. Upload a footwear image and retrieve visually similar images from a 50,025-image dataset using deep image embeddings and approximate nearest-neighbour search.

> **Status:** Working end-to-end development prototype. React, FastAPI, CLIP inference, PostgreSQL/pgvector retrieval, and dataset image delivery have been integrated and tested locally. Security hardening, image moderation, broader evaluation, and deployment preparation remain planned work.

## Overview

1. A user uploads a footwear image through the React interface.
2. FastAPI validates and decodes the image.
3. CLIP ViT-B/32 generates a 512-dimensional embedding.
4. PostgreSQL/pgvector retrieves nearest neighbours using cosine distance and HNSW.
5. FastAPI returns result metadata, similarity scores, and image URLs.
6. React displays the actual retrieved dataset images.

## System Architecture

<img width="1774" height="887" alt="Visual Search System Architecture" src="https://github.com/user-attachments/assets/62b1efb0-dabe-4e2c-8d19-556ee56d10c5" />
The system uses CLIP embeddings and PostgreSQL with pgvector
to retrieve visually similar footwear images from a dataset
of 50,025 images.   

This is an **image retrieval system**, not an e-commerce application. Retailer links, prices, carts, and purchasing are not implemented.

## Architecture

```text
React + Vite
    |
    | image upload
    v
FastAPI
    |
    +----> Image validation / decoding
    |
    v
CLIP ViT-B/32 ----> 512-dimensional embedding
    |
    v
PostgreSQL + pgvector
    |
    +----> HNSW approximate nearest-neighbour search
    |
    v
FastAPI image-serving endpoint
    |
    v
React results grid
```

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| HTTP client / icons | Axios, Lucide React |
| Backend | Python, FastAPI, Uvicorn |
| Image processing | Pillow |
| ML model | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) |
| Embeddings | NumPy, 512-dimensional float32 vectors |
| Database | PostgreSQL 16, pgvector 0.8.7 |
| Vector index | HNSW with cosine distance |
| Local database runtime | Docker Desktop |

## Dataset

The project uses the UT Zappos50K footwear dataset.

| Category | Images |
|---|---:|
| Boots | 12,832 |
| Sandals | 5,741 |
| Shoes | 30,169 |
| Slippers | 1,283 |
| **Total** | **50,025** |

The full embedding matrix has shape `(50025, 512)`. Embeddings are float32 and L2-normalised.

Generated files:

```text
data/processed/
├── embeddings_full.npy
├── image_paths_full.json
└── metadata_full.json
```

The full index has already been generated and migrated. Do not regenerate it during normal application startup.

## UI (VERSION 1)
<img width="1907" height="905" alt="Screenshot 2026-12-11 205234" src="https://github.com/user-attachments/assets/1228c912-eda6-4d3d-8b5b-e5c15aea2514" />


## Repository layout

Representative project layout; local frontend and test filenames may differ.

```text
Visual_search/
├── data/
│   ├── dataset/dataset/
│   └── processed/
│       ├── embeddings_full.npy
│       ├── image_paths_full.json
│       └── metadata_full.json
├── database/
│   ├── config.py
│   ├── connections.py
│   ├── migrate_embeddings.py
│   └── retrieval.py
├── ML/
│   ├── embedding.py
│   └── similarity.py
├── tests/
│   └── test_retrieval_smoke.py
├── frontend/                 # React + Vite; use your actual local folder name
├── .env
├── .env.example
├── compose.yaml
├── main.py
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.10 or the compatible project environment.
- Node.js and npm compatible with the installed Vite version.
- Docker Desktop with WSL2 on Windows, or a working Docker Engine.
- NVIDIA GPU and compatible PyTorch CUDA installation for GPU inference. CPU inference may work but will be slower.
- Dataset files and the generated embedding index.

## Configuration

Create `.env` in the project root. The current local setup uses host port `5433`, mapped to PostgreSQL's container port `5432`.

```dotenv
DB_HOST=localhost
DB_PORT=5433
DB_NAME=visual_search
DB_USER=visual
DB_PASSWORD=replace_with_your_local_password
```

Keep `.env` out of version control. Commit `.env.example` with placeholders only. Never publish real credentials.

## Run locally

### 1. Start PostgreSQL

Start the existing container:

```powershell
docker start visual-search-db
docker ps
```

Check database readiness:

```powershell
docker exec -it visual-search-db pg_isready -U visual -d visual_search
```

Do not create a replacement container or volume if the existing database contains the migrated 50,025 records.

### 2. Start FastAPI

From the project root in PowerShell:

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

Health endpoint:

```text
http://localhost:8000/health
```

### 3. Start React

Open another terminal and move into the Vite frontend directory. If it is named `frontend`:

```powershell
cd frontend
npm install
npm run dev
```

Vite normally serves the development frontend at:

```text
http://localhost:5173
```

If your frontend directory has another name, use that directory. Configure the frontend API base URL to point to `http://localhost:8000` for local development.

## API reference

### `GET /`

Basic service response.

```bash
curl http://localhost:8000/
```

### `GET /health`

Reports service and model status. Example response:

```json
{
  "status": "ok",
  "service": "visual-search-api",
  "model_loaded": true,
  "device": "cuda"
}
```

The device depends on the local PyTorch configuration.

### `POST /api/v1/embed`

Generates an embedding for an uploaded image. This is useful for testing the embedding pipeline separately from database retrieval.

Supported formats: JPEG, PNG, WebP. Maximum upload size: 10 MB.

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
| `file` | File | JPEG, PNG, WebP; max 10 MB | Required |
| `top_k` | Integer | 1–50 | 10 |

Example:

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

Serves a dataset image. The `image_url` returned by search can be used by the frontend to load the result.

Example:

```text
http://localhost:8000/api/v1/images/Shoes/Sneakers%20and%20Athletic%20Shoes/Example/123.jpg
```

The route must resolve requested paths under the configured dataset root and reject paths escaping that root.

## How retrieval works

### Generate an embedding

`ML/embedding.py` contains the `CLIPEmbedder`. It loads the pretrained model and processor, selects CUDA when available, and returns normalised image embeddings.

Simplified usage:

```python
from PIL import Image
from ML.embedding import CLIPEmbedder

embedder = CLIPEmbedder()
image = Image.open("shoe.jpg").convert("RGB")
query_embedding = embedder.encode_image(image)

print(query_embedding.shape)  # (512,)
```

The API loads the model once during FastAPI lifespan startup, not once per request.

### Query PostgreSQL

The retrieval module validates the vector dimension, converts it to pgvector's `Vector` type, and searches by cosine distance.

Simplified SQL:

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

The retrieval code currently applies:

```sql
SET LOCAL hnsw.ef_search = 40;
```

These are the existing experimental settings. Change them only through controlled benchmarks.

## Database state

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

The migration script is `database/migrate_embeddings.py`. It used batched inserts and `ON CONFLICT DO NOTHING`. Inspect the database state and migration script before rerunning a full migration.

## Testing

The retrieval smoke test is located at:

```text
tests/test_retrieval_smoke.py
```

Run it from the project root with the virtual environment activated:

```powershell
python -m pytest tests/test_retrieval_smoke.py -v
```

The test loads CLIP, embeds a real dataset image, queries PostgreSQL, and checks that results are returned. It verifies the integration path for that test case; it does not establish human-rated retrieval quality.

Additional automated API, moderation, rate-limit, and security tests are planned.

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

This was a small initial experiment, not a production performance guarantee. Recall@10 measures agreement with exact vector search; it does not measure human-perceived visual relevance. A similarity score of `0.86` does not mean an 86% probability of a correct match.

## Security and known limitations

This is currently a local development prototype and should not be exposed publicly as-is.

Week 2 security work is planned to include:

- Image moderation before CLIP inference.
- Evaluation of explicit-content detection thresholds and false positives/negatives.
- Stronger file validation and malformed-image handling.
- Decompression-bomb and oversized-image tests.
- Path traversal tests for image serving.
- API rate limiting and abuse testing.
- CORS restriction to intended origins.
- Secrets and error-message review.
- Automated API, database, and security tests.

Image moderation is probabilistic and cannot guarantee detection of every prohibited image. It must be evaluated on representative test cases.

Other limitations:

- Human-rated retrieval quality has not yet been evaluated systematically.
- The initial performance benchmark is small.
- The API currently opens a new PostgreSQL connection per retrieval; pooling has not been implemented.
- Concurrent GPU inference and multi-user behaviour need testing.
- Authentication, production monitoring, deployment security, and public deployment are not complete.
- Dataset licensing and usage terms should be reviewed before public deployment or redistribution.

## Roadmap

### Week 2 — Backend hardening, security and moderation
- Audit API and image-serving attack surfaces.
- Evaluate and integrate moderation before embedding generation.
- Test malformed, oversized, malicious, and inappropriate uploads.
- Add rate limiting and review CORS and secrets.
- Expand automated API, database, and security tests.
- Run end-to-end regression tests.

### Week 3 — Retrieval quality and performance
- Build a repeatable evaluation query set.
- Inspect Top-5 and Top-10 results across categories.
- Collect human relevance judgements.
- Benchmark end-to-end API latency.
- Evaluate HNSW settings through controlled experiments.

### Week 4 — Frontend refinement
- Improve responsive layout and interaction states.
- Add image-loading fallbacks and clearer errors.
- Refine result presentation.
- Consider category and subcategory filters if supported by the API.

### Week 5 — Containerisation
- Create backend and frontend Dockerfiles.
- Improve Docker Compose configuration and health checks.
- Document environment variables, database initialisation, and persistence.
- Test clean startup through Docker Compose.

### Week 6 — Documentation and portfolio readiness
- Complete architecture and data-flow documentation.
- Document setup, API contracts, model, dataset, and database.
- Publish reproducible benchmark methodology and limitations.
- Review repository hygiene and prepare a demonstration.

### Future direction — Product catalogue integration

Retailer buying links are a possible future extension, not part of the current implementation. UT Zappos50K is an image retrieval dataset, not a live product catalogue. This feature would require a separate product catalogue, product-to-image matching, reliable retailer data, and link verification.

## Acknowledgements

- UT Zappos50K footwear dataset.
- OpenAI CLIP ViT-B/32 model (`openai/clip-vit-base-patch32`).
- Hugging Face Transformers.
- PostgreSQL and pgvector.
- FastAPI and React ecosystems.
