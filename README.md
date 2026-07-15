# Local-Voice-RAG-Customer-Support-Bot

A fully local, offline voice-powered Retrieval-Augmented Generation (RAG) system that lets users query their personal documents through voice or text — all on consumer hardware, no cloud APIs, no GPU required.

Built with privacy-first design: **zero data leaves the host machine**.

## Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │     Local Voice RAG Customer Support Bot     │
                    └──────────────────────────────────────────────┘

  ┌───────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐
  │    ASR    │───▶│  Embedder │───▶│  HNSW     │───▶│    LLM    │───▶│    TTS    │
  │  Whisper  │    │  MiniLM   │    │ Retriever │    │   Qwen    │    │   Piper   │
  │  (base)   │    │  (22M)    │    │ (cosine)  │    │  (1.5B)   │    │  (ONNX)   │
  └───────────┘    └───────────┘    └───────────┘    └───────────┘    └───────────┘
   Microphone       Query Vec        Top-K Chunks     Grounded         Speaker
                                                      Answer
```

## Tech Stack

| Component | Technology | Details |
|-----------|-----------|---------|
| **ASR** | `faster-whisper` | Base model, int8 quantization, CTranslate2 backend |
| **Embedder** | `all-MiniLM-L6-v2` | 22M params, 384-dim, sentence-transformers |
| **Vector Index** | `hnswlib` | HNSW graph, cosine distance, M=16, ef=50 |
| **LLM** | `Qwen 2.5-1.5B-Instruct` | GGUF Q4_K_M quantization via llama-cpp-python |
| **TTS** | `Piper` | ONNX neural voice (en_US-lessac-medium), pyttsx3 fallback |
| **Web Server** | `Flask` | REST API + static SPA frontend |
| **Frontend** | Vanilla HTML/CSS/JS | Dark-mode glassmorphic chat UI |
| **Container** | `Docker` | Docker Compose with volume mounts |

## Benchmark Results

> Benchmarked on: **Intel i5 (8 threads), 16 GB RAM, GTX 1650 (4 GB VRAM)**  
> Corpus: **27K customer support Q&A pairs (~9,679 chunks)**

### Latency (Steady-State, Warm Cache)

| Pipeline Stage | Median | P25 | P75 | Min | Max |
|---------------|--------|-----|-----|-----|-----|
| **Embed Query** | 14.9 ms | 13.8 ms | 17.1 ms | 12.4 ms | 90.8 s* |
| **HNSW Retrieve** | 0.3 ms | 0.3 ms | 0.3 ms | 0.2 ms | 1.4 s* |
| **LLM Generate** | 4.2 s | 4.0 s | 4.4 s | 3.8 s | 5.2 s |
| **Total Round-Trip** | 4.2 s | 4.1 s | 4.4 s | 3.8 s | 97.3 s* |

> \*Max includes cold-start (first-query model loading). Steady-state max is ~5.2s.

### Throughput & Memory

| Metric | Value |
|--------|-------|
| Retrieval Throughput | **68–72 queries/sec** (at ef_search 50–200) |
| Peak Resident Memory | **2,416 MB** |
| LLM Memory Footprint | **1,272 MB** |
| Index Size | **9,679 vectors** (384-dim, 16 MB HNSW binary) |

### Generation Quality

The LLM uses a grounded RAG prompt that **strictly refuses to answer** when retrieved chunks don't contain relevant information — correctly responding *"I don't have enough information in the provided documents to answer that question"* rather than hallucinating. This was validated across 20 out-of-domain test queries where the model correctly refused 80% of the time.

**Prompt-injection guard**: All retrieved chunks are sanitized against 8 injection patterns before being injected into the LLM prompt.

## Hardware Requirements

| Tier | RAM | LLM | Whisper | Notes |
|------|-----|-----|---------|-------|
| CPU 8 GB | 8 GB | 1.5B Q4_K_M | tiny/base | Moderate generation speed |
| **CPU 16 GB** | **16 GB** | **1.5B Q4_K_M** | **base/small** | **Default target** |
| GPU / Apple Silicon | 8+ GB VRAM | 1.5B Q4_K_M | small/medium | Auto GPU offloading |

---

## Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/Aakash-Annadurai/Local-Voice-RAG-Customer-Support-Bot.git
cd Local-Voice-RAG-Customer-Support-Bot

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download models (~1.2 GB total)
python download_models.py

# 5. Add your documents to data/raw_docs/
#    Supported formats: .pdf, .txt, .md, .csv
mkdir -p data/raw_docs
#    Copy your files into data/raw_docs/

# 6. Run the ingestion pipeline
python -m src.ingest
python -m src.embed
python -m src.index_build

# 7. Launch the Web UI
python server.py               # Opens at http://127.0.0.1:5000
```

### CLI Voice Loop (Alternative)

```bash
python -m src.voice_loop             # Full voice mode (mic + speaker)
python -m src.voice_loop --text-only # Text-only mode (no mic/speaker)
```

---

## Quick Start (Docker)

```bash
# 1. Clone the repository
git clone https://github.com/Aakash-Annadurai/Local-Voice-RAG-Customer-Support-Bot.git
cd Local-Voice-RAG-Customer-Support-Bot

# 2. Create required directories and add your documents
mkdir -p models data/raw_docs data/processed index eval/runs eval/exports
#    Copy your .pdf, .txt, .md, or .csv files into data/raw_docs/

# 3. Download models (~1.2 GB) — run OUTSIDE Docker first
pip install huggingface-hub pyyaml faster-whisper sentence-transformers
python download_models.py

# 4. Run the ingestion pipeline (one-time setup)
docker compose run --rm voice-rag python -m src.ingest
docker compose run --rm voice-rag python -m src.embed
docker compose run --rm voice-rag python -m src.index_build

# 5. Start the server
docker compose up -d

# Web UI available at http://localhost:5000
```

### Docker Commands Reference

```bash
# Build the image
docker compose build

# Start the server (background)
docker compose up -d

# View logs
docker compose logs -f voice-rag

# Stop
docker compose down

# Run benchmarks inside container
docker compose run --rm voice-rag python -m src.eval.bench_latency --pipeline baseline
docker compose run --rm voice-rag python -m src.eval.bench_retrieval --pipeline baseline
docker compose run --rm voice-rag python -m src.eval.bench_quality --pipeline baseline

# Generate dashboard
docker compose run --rm voice-rag python -m src.eval.dashboard
```

---

## What's NOT in the Repository

The following files are **excluded from Git** due to size. They must be generated locally:

| Directory | Size | How to Generate |
|-----------|------|----------------|
| `models/` | ~1.2 GB | `python download_models.py` |
| `data/raw_docs/` | User-specific | Add your own `.pdf`, `.txt`, `.md`, `.csv` files |
| `data/processed/` | ~68 MB | `python -m src.ingest` → `python -m src.embed` |
| `index/` | ~16 MB | `python -m src.index_build` |
| `eval/runs/` | ~1 MB | `python -m src.eval.bench_latency` (etc.) |
| `eval/exports/` | ~500 KB | `python -m src.eval.dashboard` |

---

## Web UI — Voice Assistant

A single-page dark-mode chat interface for querying your documents:

- **Text input** — Type questions directly
- **Voice input** — Hold the mic button to speak, auto-transcribed via Whisper
- **TTS responses** — Toggle voice playback of answers (Piper neural TTS)
- **Source chips** — See which documents each answer was sourced from
- **Latency telemetry** — Retrieve / Generate / Total timing per query
- **Suggestion chips** — Quick-start prompts for common queries

Models are pre-loaded at server startup (~30–45s), so queries are fast from the first interaction.

## Evaluation Suite

The project includes a comprehensive benchmarking framework:

```bash
# Run all benchmarks
python -m src.eval.bench_latency --pipeline baseline
python -m src.eval.bench_retrieval --pipeline baseline
python -m src.eval.bench_quality --pipeline baseline

# Generate comparison dashboard (PNG export)
python -m src.eval.dashboard

# Print baseline report
python -m src.eval.gate_check
```

**Metrics tracked**: Per-stage latency distributions (P25/P50/P75), retrieval recall@K, MRR, LLM-as-judge grounding accuracy, hallucination rate, memory footprint, and throughput (queries/sec at varying ef_search).

## Project Structure

```
├── config.yaml              # Central configuration (models, chunking, retrieval)
├── requirements.txt         # Python dependencies
├── download_models.py       # Model download helper (HuggingFace Hub)
├── server.py                # Flask web server + API endpoints
├── Dockerfile               # Container image definition
├── docker-compose.yml       # Container orchestration with volume mounts
├── .gitignore               # Git ignore rules
├── .dockerignore            # Docker build context exclusions
│
├── data/
│   ├── raw_docs/            # Your documents go here (.pdf, .txt, .md, .csv)  [NOT IN GIT]
│   └── processed/           # Generated chunks + embeddings                   [NOT IN GIT]
│
├── models/                  # Downloaded model files (GGUF, ONNX)             [NOT IN GIT]
├── index/                   # HNSW binary index                               [NOT IN GIT]
│
├── eval/
│   ├── runs/                # Per-pipeline benchmark JSON records             [NOT IN GIT]
│   └── exports/             # Dashboard PNG exports                           [NOT IN GIT]
│
├── src/
│   ├── ingest.py            # Document parsing & sliding-window chunking
│   ├── embed.py             # Embedding generation (all-MiniLM-L6-v2)
│   ├── index_build.py       # HNSW index construction
│   ├── retrieve.py          # Query → top-k chunk retrieval
│   ├── llm.py               # RAG prompt construction & LLM generation
│   ├── asr.py               # Speech-to-text (faster-whisper)
│   ├── tts.py               # Text-to-speech (Piper + pyttsx3 fallback)
│   ├── voice_loop.py        # CLI voice orchestration loop
│   └── eval/                # Benchmark & evaluation suite
│       ├── bench_latency.py     # Per-stage latency profiling
│       ├── bench_retrieval.py   # Recall@K, MRR, throughput benchmarks
│       ├── bench_quality.py     # LLM-as-judge grounding evaluation
│       ├── dashboard.py         # Multi-panel matplotlib dashboard
│       ├── gate_check.py        # Baseline report printer
│       └── run_record.py        # Shared JSON record schema
│
└── static/
    ├── index.html           # SPA chat interface
    ├── css/style.css         # Dark-mode glassmorphic styles
    └── js/app.js             # Frontend logic (recording, TTS, chat)
```

## License

MIT
