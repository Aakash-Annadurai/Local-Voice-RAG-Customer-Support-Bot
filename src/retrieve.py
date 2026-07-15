"""
Retrieval module.

Embeds a query, searches the HNSW index, and returns top-k chunk texts
with similarity scores.

Usage (as library):
    from src.retrieve import Retriever
    r = Retriever()
    results = r.query("What is the tallest volcano?", k=5)
"""

import json
from pathlib import Path

import numpy as np
import hnswlib
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


class Retriever:
    """
    Retrieval engine: embed query → HNSW knn_query → return top-k chunks.

    Lazy-loads embedding model, index, and chunk lookup on first query.
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()

        self.config = config
        embedding_cfg = config.get("embedding", {})
        index_cfg = config.get("index", {})
        retrieval_cfg = config.get("retrieval", {})
        model_cfg = config.get("models", {}).get("embedder", {})

        self._index_path = Path(index_cfg.get("path", "index/hnsw.bin"))
        self._lookup_path = Path(embedding_cfg.get(
            "chunk_lookup_file", "data/processed/chunk_lookup.json"
        ))
        self._embeddings_path = Path(embedding_cfg.get(
            "embeddings_file", "data/processed/embeddings.npy"
        ))
        self._model_name = model_cfg.get("model_name", "all-MiniLM-L6-v2")
        self._ef_search = index_cfg.get("ef_search", 50)
        self._default_k = retrieval_cfg.get("top_k", 5)

        # Lazily loaded
        self._index = None
        self._chunk_lookup = None
        self._dim = None

    def _ensure_loaded(self):
        """Load index and lookup if not already loaded."""
        if self._index is not None:
            return

        if not self._index_path.exists():
            raise FileNotFoundError(
                f"HNSW index not found: {self._index_path}\n"
                "Run 'python src/index_build.py' first."
            )
        if not self._lookup_path.exists():
            raise FileNotFoundError(
                f"Chunk lookup not found: {self._lookup_path}\n"
                "Run 'python src/embed.py' first."
            )

        # Load chunk lookup
        with open(self._lookup_path, "r", encoding="utf-8") as f:
            self._chunk_lookup = json.load(f)

        # Determine embedding dimension from saved embeddings
        embeddings = np.load(str(self._embeddings_path))
        self._dim = embeddings.shape[1]
        num_elements = embeddings.shape[0]

        # Load HNSW index
        self._index = hnswlib.Index(
            space=self.config.get("index", {}).get("space", "cosine"),
            dim=self._dim,
        )
        self._index.load_index(str(self._index_path), max_elements=num_elements)
        self._num_elements = num_elements
        self._index.set_ef(self._ef_search)

        print(f"[retrieve] Loaded index ({num_elements} elements, dim={self._dim})")

    def query(
        self,
        query_text: str,
        k: int | None = None,
        ef_search: int | None = None,
    ) -> list[dict]:
        """
        Retrieve top-k chunks for a query.

        Returns a list of dicts with keys:
            - chunk_id, doc_id, source_file, raw_text
            - score (cosine similarity, higher = more similar)
            - rank (1-indexed)
        """
        self._ensure_loaded()

        if k is None:
            k = self._default_k

        # Clamp k to the actual number of indexed elements to avoid
        # hnswlib's "Cannot return results in contiguous 2D array" error.
        k = min(k, self._num_elements)

        # ef must be >= k for hnswlib to function correctly
        effective_ef = max(self._ef_search, k)
        self._index.set_ef(effective_ef if ef_search is None else max(ef_search, k))

        # Embed query
        from src.embed import embed_query
        query_vec = embed_query(query_text, self._model_name)
        query_vec = query_vec.reshape(1, -1)

        # Search
        labels, distances = self._index.knn_query(query_vec, k=k)

        # Convert to results
        results = []
        for rank, (label, dist) in enumerate(
            zip(labels[0], distances[0]), start=1
        ):
            label_str = str(int(label))
            chunk_info = self._chunk_lookup.get(label_str, {})

            # For cosine space, hnswlib returns 1 - cosine_similarity
            # so similarity = 1 - distance
            score = 1.0 - float(dist)

            results.append({
                "rank": rank,
                "score": round(score, 4),
                "chunk_id": chunk_info.get("chunk_id", label_str),
                "doc_id": chunk_info.get("doc_id", ""),
                "source_file": chunk_info.get("source_file", ""),
                "raw_text": chunk_info.get("raw_text", ""),
            })

        return results

    def query_vector(
        self,
        query_vec: np.ndarray,
        k: int | None = None,
        ef_search: int | None = None,
    ) -> list[dict]:
        """Retrieve top-k chunks using a pre-computed query vector."""
        self._ensure_loaded()

        if k is None:
            k = self._default_k

        # Clamp k to the actual number of indexed elements
        k = min(k, self._num_elements)

        effective_ef = max(self._ef_search, k)
        self._index.set_ef(effective_ef if ef_search is None else max(ef_search, k))

        query_vec = query_vec.reshape(1, -1)
        labels, distances = self._index.knn_query(query_vec, k=k)

        results = []
        for rank, (label, dist) in enumerate(
            zip(labels[0], distances[0]), start=1
        ):
            label_str = str(int(label))
            chunk_info = self._chunk_lookup.get(label_str, {})
            score = 1.0 - float(dist)
            results.append({
                "rank": rank,
                "score": round(score, 4),
                "chunk_id": chunk_info.get("chunk_id", label_str),
                "doc_id": chunk_info.get("doc_id", ""),
                "source_file": chunk_info.get("source_file", ""),
                "raw_text": chunk_info.get("raw_text", ""),
            })

        return results


def main():
    """Interactive retrieval demo."""
    retriever = Retriever()

    print("\n[retrieve] Interactive retrieval demo. Type 'quit' to exit.\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        results = retriever.query(query)
        print(f"\nTop-{len(results)} results:")
        for r in results:
            print(f"  [{r['rank']}] score={r['score']:.4f} | "
                  f"{r['source_file']} | {r['raw_text'][:100]}...")
        print()


if __name__ == "__main__":
    main()
