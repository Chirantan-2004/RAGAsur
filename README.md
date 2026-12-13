# RAGAsur

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Models](https://img.shields.io/badge/Models-BGE--small%20%2B%20MiniLM-F59E0B?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Architecture](https://img.shields.io/badge/RAG-Zero--Framework-111827?style=flat-square)

**RAGAsur** is a framework-free, production-oriented **Hybrid Retrieval-Augmented Generation (RAG)** engine built from scratch in pure Python—without LangChain or LlamaIndex. It combines dense semantic search, BM25 lexical search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, a calibrated Confidence Gate, and a fail-fast multi-provider LLM chain behind a FastAPI backend and custom dark-themed web interface.

![RAGAsur Web UI](docs/ragasur_ui.png)

---

## Table of Contents

- [Architecture](#architecture)
- [Core Engineering Features](#core-engineering-features)
- [Benchmark Results](#benchmark-results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Configuration & Tuning](#configuration--tuning)
- [REST API Reference](#rest-api-reference)
- [Docker & Deployment](#docker--deployment)

---

## Architecture

```mermaid
flowchart TD
    A[Multi-PDF Corpus<br/>PyMuPDF + Sentence-Aware Chunking + Bibliography Cutoff] --> B[Per-PDF SHA-256 Disk Cache<br/>Incremental JSON + Float32 NPY Vectors]
    B --> C[Dense Search<br/>BAAI/bge-small-en-v1.5 + NumPy Cosine]
    B --> D[Sparse Search<br/>BM25Okapi + Stopword Tokenizer]
    C --> E[Reciprocal Rank Fusion<br/>Top 15 Candidates, k = 60]
    D --> E
    E --> F[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    F --> G{Confidence Gate<br/>Top Score >= -6.5?}
    G -- No --> H[Instant Grounded Refusal<br/>0 ms LLM API Cost]
    G -- Yes --> I[Fail-Fast Multi-Provider LLM Chain<br/>Groq → Gemini → Mistral → OpenRouter]
    I --> J[Cited Answer + Retrieval Telemetry]

```

### End-to-End Pipeline Flow

1. **Ingestion & Sentence-Aware Chunking (`src/ingestion.py`):** Extracts text page-by-page using PyMuPDF, repairs line-break hyphenation (`hyphen-\nation` → `hyphenation`), strips standalone `REFERENCES` sections to prevent bibliography noise, and groups complete sentences into overlapping windows (`max_words=250`, `overlap_sentences=2`) tagged with source filename and page numbers.
2. **Incremental Per-PDF Caching (`src/retriever.py`):** Computes a SHA-256 fingerprint for each individual PDF + embedding model pair. Previously indexed PDFs load directly from `.rag_cache/` in milliseconds, while newly uploaded PDFs are embedded incrementally.
3. **Dual-Channel Retrieval + RRF (`src/retriever.py`):** Retrieves the top 20 chunks via `BAAI/bge-small-en-v1.5` cosine similarity (384-d normalized vectors) and top 20 via `BM25Okapi`, then merges both rankings using Reciprocal Rank Fusion ($\text{score} = \sum \frac{1}{60 + \text{rank}}$) to select the top 15 candidates.
4. **Cross-Encoder Reranking (`src/retriever.py`):** Scores all 15 `(query, chunk)` pairs jointly using `cross-encoder/ms-marco-MiniLM-L-6-v2` and returns the top-$K$ chunks sorted by relevance logit.
5. **Confidence Gate & Grounded Failover (`src/generator.py`):** If the highest rerank score falls below `-6.5`, RAGAsur refuses immediately at `0 ms` LLM cost. Otherwise, it builds a strict citation-enforced prompt and routes across `Groq → Gemini → Mistral → OpenRouter` with single-attempt fail-fast timeouts.

---

## Core Engineering Features

* **Zero-Framework Retrieval Engine:** Full mathematical and systems visibility across chunking, vector dot-product search, BM25 scoring, RRF rank merging, and cross-encoder reranking without black-box abstractions.
* **Incremental Disk Persistence:** Per-PDF JSON + NumPy `.npy` caching avoids re-embedding unchanged documents whenever new files are added to `data/`.
* **Calibrated Out-of-Domain Blocking:** Uses cross-encoder relevance logits (`-6.5` threshold) to reject off-topic queries before making external API calls, reducing unnecessary token spend and unsupported answers.
* **Fail-Fast Multi-Provider Resilience:** Configures SDK clients with `max_retries=0` / `attempts=1` and 15-second timeouts so rate limits (`429`) or provider stalls immediately hop to the next configured LLM backend.
* **Interactive Telemetry UI & REST API:** Vanilla HTML/CSS/JS frontend featuring live PDF drag/upload indexing, Top-$K$ and Confidence Gate sliders, primary provider override, inline citation pills, and a collapsible **Retrieval Inspector** showing Dense, BM25, RRF, and Rerank metrics per source chunk.

---

## Benchmark Results

Evaluated via `eval_benchmark.py` across **1,669 chunks** spanning **6 multi-domain PDFs** (`Top-4`, CPU):

| Method | Recall@1 | Recall@4 | MRR@4 | Avg Latency |
| --- | --- | --- | --- | --- |
| **Dense Only (`BAAI/bge-small-en-v1.5`)** | 92.9% | 100.0% | 0.9464 | 31 ms |
| **BM25 Only (`BM25Okapi`)** | 78.6% | 92.9% | 0.8393 | 5 ms |
| **Hybrid (RRF, `k=60`)** | 92.9% | 100.0% | 0.9464 | 36 ms |
| **Hybrid + Cross-Encoder Rerank** | 92.9% | 100.0% | 0.9464 | 1309 ms |

### Cache & Confidence Gate Telemetry

* **Incremental Cache Startup:** `199.3 ms` to load 1,669 chunks and `(1669, 384)` float32 vectors across 6 cached PDFs.
* **Confidence Gate (`-6.5` threshold):**
* **In-domain pass rate:** `14/14` queries passed (`0.0%` false refusals).
* **Out-of-domain block rate:** `4/4` off-topic queries blocked before LLM execution (`0 ms` API latency).
* **Observed score separation:** `-5.06` lowest in-domain top score vs. `-7.29` highest out-of-domain top score (`2.23`-point clean margin).



---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **PDF Parsing** | PyMuPDF (`pymupdf`) |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` (384-d) via `sentence-transformers` + NumPy |
| **Sparse Retrieval** | `rank-bm25` (`BM25Okapi`) + custom stopword tokenizer |
| **Reranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM Failover Chain** | Groq (`llama-3.1-8b-instant`), Gemini (`gemini-3.5-flash-lite`), Mistral (`mistral-small-latest`), OpenRouter (`google/gemma-4-26b-a4b-it:free`) |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | Vanilla HTML5, CSS3, ES6+ JavaScript |
| **Containerization** | Docker (`python:3.12-slim` + CPU-only PyTorch) |

---

## Project Structure

```text
RAGAsur/
├── api.py                  # FastAPI server, lifespan loader, REST endpoints & static mount
├── run_cli.py              # Interactive terminal chat interface
├── eval_benchmark.py       # Multi-PDF Recall@1, Recall@4, MRR@4, latency & OOD evaluation
├── Dockerfile              # CPU-optimized multi-layer Docker image
├── .dockerignore           # Excludes venv, caches, secrets & dev artifacts from image
├── .gitignore              # Keeps .env, .venv, and .rag_cache out of version control
├── .env.example            # Template for LLM provider API keys
├── requirements.txt        # Production Python dependencies
├── src/
│   ├── __init__.py
│   ├── ingestion.py        # PDF extraction, hyphen repair, bibliography cutoff & chunking
│   ├── retriever.py        # Per-PDF SHA-256 cache, dense/sparse search, RRF & reranker
│   └── generator.py        # Confidence Gate, strict inline-citation prompt & LLM failover
├── static/
│   ├── index.html          # Main RAGAsur web interface
│   ├── style.css           # Dark graphite/electric-blue theme & citation pill styles
│   └── app.js              # Fetch client, live PDF upload & Retrieval Inspector renderer
├── data/                   # Indexed PDF corpus
└── docs/                   # UI screenshots and architecture assets

```

---

## Quickstart

### 1. Clone & Create a Virtual Environment

```bash
git clone [https://github.com/](https://github.com/)<your-username>/RAGAsur.git
cd RAGAsur
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

```

### 2. Install Dependencies

```bash
pip install -r requirements.txt

```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add **at least one** API key (configuring multiple providers enables automatic failover):

```bash
cp .env.example .env

```

```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here

```

### 4. Place PDFs & Launch RAGAsur

Add one or more `.pdf` files into `data/` (or upload them directly through the web sidebar once running), then start the FastAPI server:

```bash
uvicorn api:app --reload

```

* **Web Interface:** `http://127.0.0.1:8000`
* **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Optional: CLI Mode & Benchmark Suite

```bash
# Run interactive terminal Q&A
python run_cli.py

# Run multi-PDF retrieval & Confidence Gate benchmark
python eval_benchmark.py

```

---

## Configuration & Tuning

| Setting | Location | Default | Purpose |
| --- | --- | --- | --- |
| `PROVIDER_ORDER` | `src/generator.py` | `["Groq", "Gemini", "Mistral", "OpenRouter"]` | Controls primary-to-backup failover priority |
| `MIN_RERANK_SCORE` | `src/generator.py` / `api.py` | `-6.5` | Cross-encoder logit threshold for blocking out-of-domain queries |
| `max_words` | `src/ingestion.py` | `250` | Maximum word budget per sentence-aligned chunk |
| `overlap_sentences` | `src/ingestion.py` | `2` | Number of trailing sentences carried into the next chunk |
| `rrf_k` | `src/retriever.py` | `60` | Smoothing constant for Reciprocal Rank Fusion |
| `top_k` | `api.py` / UI slider | `4` | Number of reranked chunks passed into the LLM context window |

### Optional CPU Acceleration (ONNX Runtime)

`src/retriever.py` automatically checks for ONNX Runtime export support and caches exported graphs under `.rag_cache/onnx_models/`, falling back cleanly to PyTorch if unavailable. On 64-bit Python environments, you can enable ONNX CPU execution with:

```bash
pip install --only-binary=:all: optimum onnxruntime

```

---

## REST API Reference

### `GET /api/status`

Returns indexed document metadata, total chunk count, and the active LLM failover chain.

```json
{
  "total_chunks": 1669,
  "documents": [
    { "name": "AI_Ml_paper1.pdf", "chunks": 29 },
    { "name": "SE_paper.pdf", "chunks": 988 }
  ],
  "providers": ["Groq", "Gemini", "Mistral", "OpenRouter"]
}

```

### `POST /api/query`

Executes hybrid retrieval, cross-encoder reranking, confidence gating, and cited answer generation.

**Request Body:**

```json
{
  "query": "What is the spiral model and what are its phases?",
  "top_k": 4,
  "min_rerank_score": -6.5,
  "preferred_provider": "Groq"
}

```

**Response Body:**

```json
{
  "answer": "The spiral model is a risk-driven software process model [SE_paper.pdf | Chunk 1394 | Pages 465, 466]...",
  "llm_called": true,
  "provider": "Groq",
  "retrieve_ms": 412.4,
  "generate_ms": 580.2,
  "hits": [
    {
      "source": "SE_paper.pdf",
      "chunk_id": 1394,
      "pages": [465, 466],
      "text": "...",
      "rerank_score": 6.412,
      "rrf_rank": 1,
      "dense_rank": 1,
      "sparse_rank": 2
    }
  ]
}

```

### `POST /api/upload`

Accepts a `multipart/form-data` PDF upload (`file`), saves it to `data/`, embeds only the new document into `.rag_cache/`, and updates the live index in memory.

---

## Docker & Deployment

### Build & Run Locally

```bash
docker build -t ragasur .
docker run -p 8000:8000 --env-file .env ragasur

```

### Cloud Hosting Notes

* **Memory Sizing:** Running PyTorch alongside both local transformer models (`BAAI/bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2`) typically requires **~750 MB–1.2 GB RAM**. Deploy the Docker container on an instance with **at least 2 GB RAM** (such as Render's 2 GB tier, Railway, or a VPS) rather than a 512 MB micro-tier.
* **Persistent Disk (Optional):** Mount `/app/.rag_cache` and `/app/data` to a persistent volume in production so uploaded PDFs and precomputed embeddings survive container restarts.

---

## License

MIT License — feel free to use, modify, and build upon **RAGAsur**.
