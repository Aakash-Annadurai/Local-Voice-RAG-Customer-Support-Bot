"""
HNSW vector index construction.

Builds a plain HNSW graph over the embeddings using hnswlib and persists
it to index/hnsw.bin.

Usage:
    python src/index_build.py
    python src/index_build.py --config path/to/config.yaml
"""

import argparse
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


def build_index(config: dict | None = None):
    """
    Load embeddings and build HNSW index.

    Parameters from config.yaml:
        space: cosine (default)
        M: 16
        ef_construction: 200
    """
    if config is None:
        config = load_config()

    embedding_cfg = config.get("embedding", {})
    index_cfg = config.get("index", {})

    embeddings_file = Path(embedding_cfg.get("embeddings_file", "data/processed/embeddings.npy"))
    index_path = Path(index_cfg.get("path", "index/hnsw.bin"))
    space = index_cfg.get("space", "cosine")
    M = index_cfg.get("M", 16)
    ef_construction = index_cfg.get("ef_construction", 200)

    if not embeddings_file.exists():
        print(f"[index_build] ERROR: Embeddings file not found: {embeddings_file}")
        print("[index_build] Run 'python src/embed.py' first.")
        return

    # Load embeddings
    embeddings = np.load(str(embeddings_file))
    num_elements, dim = embeddings.shape
    print(f"[index_build] Loaded {num_elements} embeddings of dimension {dim}")

    # Build HNSW index
    print(f"[index_build] Building HNSW index (space={space}, M={M}, "
          f"ef_construction={ef_construction})...")

    index = hnswlib.Index(space=space, dim=dim)
    index.init_index(max_elements=num_elements, ef_construction=ef_construction, M=M)

    # Add items with sequential IDs
    ids = np.arange(num_elements)
    index.add_items(embeddings, ids)

    print(f"[index_build] Index built with {index.get_current_count()} elements")

    # Save index
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index.save_index(str(index_path))
    print(f"[index_build] Saved index to {index_path}")


def main():
    parser = argparse.ArgumentParser(description="Build HNSW vector index")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    build_index(config)


if __name__ == "__main__":
    main()
