# VisualSearch

**A cross-web visual similarity search engine.** Upload an image and get back the most visually similar images from an indexed collection of web images, ranked by visual similarity rather than filenames or text.

---

## Overview

Most image search relies on text: filenames, captions, or surrounding page content. VisualSearch works from the image itself. It converts every image into a numerical representation (an *embedding*) using a pretrained vision model, then finds the closest matches in vector space.

**Example:** upload a photo of a black Nike-style sneaker and VisualSearch returns visually similar sneakers: matching shapes, colors, and styles, along with the web page each image came from.

The project is an end-to-end retrieval system, not just a model demo. It covers image collection, embedding generation, vector storage, similarity search, a REST API, and a web interface.

## Features

- **Image-to-image search:** upload any image and retrieve its nearest visual neighbors
- **Ranked results with similarity scores:** every result includes a cosine similarity score
- **Source linking:** each result links back to the page it was collected from
- **Configurable retrieval:** adjustable Top-K and similarity thresholds
- **Category filtering:** narrow results to a category such as shoes, watches, or bags
- **Duplicate suppression:** avoids returning identical or near-identical copies
- **Model comparison:** CLIP and ResNet embeddings can be benchmarked against each other

## How It Works

VisualSearch has two pipelines that share the same embedding model: an **indexing pipeline** that builds the searchable collection, and a **query pipeline** that serves searches.

### Indexing pipeline

```
Image URL → Download → Validate → Resize / Normalize → Embedding → Store
```

Each indexed image is stored with its image URL, source page URL, category, dimensions, and embedding vector.

### Query pipeline

```
Uploaded image → Preprocess → Embedding → Vector similarity search → Top-K results
```

### The core idea

An image is passed through a pretrained vision model (CLIP) to produce a fixed-length vector. Instead of comparing raw pixels, the system compares these vectors using cosine similarity:

```
cosine_similarity(A, B) = (A · B) / (‖A‖ ‖B‖)
```

where `A` is the query image embedding and `B` is a database image embedding. Higher values mean the images are closer in embedding space, and therefore more visually and semantically similar.

CLIP is used as the primary model because its embeddings capture rich semantic relationships between images. ResNet serves as a baseline for comparison. No model is trained from scratch; the project builds the complete system around pretrained models.

## Architecture

```
┌─────────────────────┐
│      Frontend       │   HTML / CSS / JavaScript
└──────────┬──────────┘
           │ image upload
           ▼
┌─────────────────────┐
│       FastAPI       │   REST API
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ Image Preprocessing │   validate, convert to RGB, resize, normalize
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ CLIP / ResNet Model │   image → embedding vector
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│    Vector Search    │   PostgreSQL + pgvector (FAISS for experiments)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ Ranked Image Results│   similarity score + source link
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│       Frontend      │   result gallery
└─────────────────────┘
```

## Tech Stack

| Layer | Technologies |
|---|---|
| Machine learning / CV | Python, PyTorch, OpenCLIP / CLIP, ResNet, NumPy, Pillow, OpenCV |
| Backend | FastAPI, Pydantic, Uvicorn |
| Data and search | PostgreSQL, pgvector (FAISS for experimentation) |
| Image collection | Requests, BeautifulSoup |
| Frontend | HTML, CSS, JavaScript |
| Packaging | Docker |

## Data Model

Images are stored in PostgreSQL with a pgvector column for the embedding.

```sql
CREATE TABLE images (
    id          BIGSERIAL PRIMARY KEY,
    image_url   TEXT NOT NULL,
    source_url  TEXT,
    category    VARCHAR(100),
    width       INT,
    height      INT,
    embedding   VECTOR(<dim>),   -- dimension matches the chosen model
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Nearest-neighbor lookup uses pgvector's cosine distance operator:

```sql
SELECT id, image_url, source_url
FROM images
ORDER BY embedding <=> :query_embedding
LIMIT 20;
```

## API

### `POST /search`

Upload an image and receive the most similar indexed images.

**Request:** `multipart/form-data` with an `image` file.

**Response:**

```json
{
  "query_image": "...",
  "results": [
    {
      "image_url": "...",
      "source_url": "...",
      "similarity": 0.91
    }
  ]
}
```

### `POST /index`

Add an image to the searchable collection.

```json
{
  "image_url": "...",
  "source_url": "...",
  "category": "shoes"
}
```

### `GET /health`

Basic health check. Returns `{ "status": "ok" }`.

## Project Structure

```
visualsearch/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── routes/
│   │   ├── services/
│   │   │   ├── embedding_service.py
│   │   │   ├── search_service.py
│   │   │   └── image_service.py
│   │   └── database/
│   │       ├── connection.py
│   │       └── queries.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── models/
├── scripts/
│   ├── scrape_images.py
│   ├── build_index.py
│   └── benchmark.py
├── tests/
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Evaluation

Retrieval quality is measured rather than judged by eye. A test set of query images with known similar images is used to compute:

- **Precision@K:** the fraction of the top K results that are relevant
  `Precision@K = relevant results in top K / K`
- **Query latency:** average time per search
- **Indexing speed:** time to embed and store images
- **Embedding size and storage:** dimensions and disk footprint per model

CLIP and ResNet are compared across these metrics, and across different K values and similarity thresholds.

| Model | Images | Embedding Dim | Avg. Query Time | Precision@10 |
|---|---|---|---|---|
| ResNet | – | – | – | – |
| CLIP | – | – | – | – |

*Results are filled in from measured runs.*

## Responsible Data Collection

Web images are collected only where permitted. The collection scripts are intended to respect each website's terms of service and `robots.txt`, as well as applicable laws. The index stores image URLs, source links, and embeddings so that results always point back to the original source.

## What This Project Demonstrates

- Computer vision and deep learning with pretrained foundation models
- Embedding-based retrieval and similarity search
- Vector databases (PostgreSQL + pgvector)
- Web data collection and image processing pipelines
- REST API design with FastAPI
- Frontend integration and end-to-end system design
