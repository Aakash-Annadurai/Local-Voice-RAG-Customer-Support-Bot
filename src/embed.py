"""
Embedding generation.

Loads all-MiniLM-L6-v2 via sentence-transformers, embeds every chunk from
chunks.jsonl, and saves embeddings as a float32 numpy array plus an
id-to-chunk lookup table.

Usage:
    python src/embed.py
    python src/embed.py --config path/to/config.yaml
"""

import json
import argparse
from pathlib import Path

import numpy as np
import yaml

# Singleton embedder instance
_embedder = None
_embedder_model_name = None


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def load_embedder(model_name: str = "all-MiniLM-L6-v2"):
    """
    Load the sentence-transformer embedding model (singleton).
    Returns the model instance.
    """
    global _embedder, _embedder_model_name
    if _embedder is not None and _embedder_model_name == model_name:
        return _embedder

    from sentence_transformers import SentenceTransformer
    print(f"[embed] Loading embedding model: {model_name}")
    _embedder = SentenceTransformer(model_name)
    _embedder_model_name = model_name
    dim_fn = getattr(_embedder, "get_embedding_dimension", None) or _embedder.get_sentence_embedding_dimension
    print(f"[embed] Model loaded. Embedding dimension: {dim_fn()}")
    return _embedder


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Embed a list of texts using the sentence-transformer model.
    Returns a float32 numpy array of shape (len(texts), dim).
    """
    model = load_embedder(model_name)
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity via dot product
    )
    return embeddings.astype(np.float32)


def embed_query(query: str, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Embed a single query string. Returns a 1D float32 array."""
    model = load_embedder(model_name)
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding.astype(np.float32)[0]


def build_embeddings(config: dict | None = None):
    """
    Load chunks from chunks.jsonl, embed them, and save outputs.

    Produces:
        - data/processed/embeddings.npy (float32 numpy array)
        - data/processed/chunk_lookup.json (id → chunk metadata)
    """
    if config is None:
        config = load_config()

    ingestion_cfg = config.get("ingestion", {})
    embedding_cfg = config.get("embedding", {})
    model_cfg = config.get("models", {}).get("embedder", {})

    chunks_file = Path(ingestion_cfg.get("chunks_file", "data/processed/chunks.jsonl"))
    embeddings_file = Path(embedding_cfg.get("embeddings_file", "data/processed/embeddings.npy"))
    lookup_file = Path(embedding_cfg.get("chunk_lookup_file", "data/processed/chunk_lookup.json"))
    model_name = model_cfg.get("model_name", "all-MiniLM-L6-v2")

    if not chunks_file.exists():
        print(f"[embed] ERROR: Chunks file not found: {chunks_file}")
        print("[embed] Run 'python src/ingest.py' first.")
        return

    # Load chunks
    chunks = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    if not chunks:
        print("[embed] ERROR: No chunks found in chunks file.")
        return

    print(f"[embed] Loaded {len(chunks)} chunks from {chunks_file}")

    # Extract texts and build lookup
    texts = [c["raw_text"] for c in chunks]
    chunk_lookup = {}
    for i, c in enumerate(chunks):
        chunk_lookup[str(i)] = {
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "source_file": c["source_file"],
            "raw_text": c["raw_text"],
            "char_start": c.get("char_start", 0),
            "char_end": c.get("char_end", 0),
        }

    # Embed
    print(f"[embed] Embedding {len(texts)} chunks with {model_name}...")
    embeddings = embed_texts(texts, model_name)
    print(f"[embed] Embeddings shape: {embeddings.shape}")

    # Save
    embeddings_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(embeddings_file), embeddings)
    print(f"[embed] Saved embeddings to {embeddings_file}")

    with open(lookup_file, "w", encoding="utf-8") as f:
        json.dump(chunk_lookup, f, ensure_ascii=False, indent=2)
    print(f"[embed] Saved chunk lookup ({len(chunk_lookup)} entries) to {lookup_file}")


def main():
    parser = argparse.ArgumentParser(description="Embed document chunks")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    build_embeddings(config)


if __name__ == "__main__":
    main()
