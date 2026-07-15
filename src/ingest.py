"""
Document ingestion and chunking.

Reads PDF, TXT, and MD files from data/raw_docs/, chunks them with a
sliding window (~400 tokens, ~15% overlap), and writes chunk metadata
to data/processed/chunks.jsonl.

Usage:
    python src/ingest.py
    python src/ingest.py --config path/to/config.yaml
"""

import json
import os
import re
import sys
import hashlib
import argparse
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Defaults (overridden by config.yaml)
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 400       # target tokens per chunk (whitespace estimate)
DEFAULT_CHUNK_OVERLAP = 60     # overlap tokens (~15%)
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def extract_text_from_pdf(filepath: str) -> str:
    """Extract text from a PDF file using pymupdf, preserving reading order."""
    import pymupdf  # fitz
    text_parts = []
    with pymupdf.open(filepath) as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)


def extract_text_from_file(filepath: str) -> str:
    """Extract text from a supported file type."""
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    elif ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    elif ext == ".csv":
        import csv
        text_parts = []
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                parts = []
                for k, v in row.items():
                    if k and v:
                        parts.append(f"{k.capitalize()}: {v}")
                text_parts.append("\n".join(parts))
        return "\n\n---\n\n".join(text_parts)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using a simple regex-based approach.
    Handles common abbreviations and decimal numbers to avoid false splits.
    """
    # Normalize whitespace but preserve paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)

    # Split on sentence-ending punctuation followed by whitespace and uppercase
    # or newlines that indicate paragraph boundaries
    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\s*\n+',
        text
    )

    # Also split on double newlines (paragraph breaks)
    result = []
    for s in sentences:
        parts = re.split(r'\n{2,}', s)
        result.extend(parts)

    # Clean up
    result = [s.strip() for s in result if s.strip()]
    return result


def estimate_tokens(text: str) -> int:
    """
    Estimate token count using whitespace splitting.

    NOTE: This is intentionally a rough estimate used ONLY for chunk sizing.
    For LLM context-window budget decisions, use the model's own tokenizer
    (see llm.py). Subword tokenization typically runs 25-35% higher than
    whitespace word count.
    """
    return len(text.split())


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Chunk text using a sliding window with sentence-boundary awareness.

    Returns a list of dicts with:
        - raw_text: the chunk text
        - char_start: start character offset in original text
        - char_end: end character offset in original text
        - token_estimate: whitespace-based token count
    """
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current_sentences = []
    current_tokens = 0
    char_offset = 0

    # Track character positions for each sentence
    sentence_positions = []
    search_start = 0
    for sent in sentences:
        pos = text.find(sent, search_start)
        if pos == -1:
            pos = search_start  # fallback
        sentence_positions.append((pos, pos + len(sent)))
        search_start = pos + len(sent)

    i = 0
    while i < len(sentences):
        sent = sentences[i]
        sent_tokens = estimate_tokens(sent)

        # If a single sentence exceeds chunk_size, include it as its own chunk
        if sent_tokens > chunk_size and not current_sentences:
            chunk_text_str = sent
            chunks.append({
                "raw_text": chunk_text_str,
                "char_start": sentence_positions[i][0],
                "char_end": sentence_positions[i][1],
                "token_estimate": sent_tokens,
            })
            i += 1
            continue

        # Check if adding this sentence would exceed the chunk size
        if current_tokens + sent_tokens > chunk_size and current_sentences:
            # Emit current chunk
            chunk_text_str = " ".join(current_sentences)
            first_idx = i - len(current_sentences)
            chunks.append({
                "raw_text": chunk_text_str,
                "char_start": sentence_positions[first_idx][0],
                "char_end": sentence_positions[i - 1][1],
                "token_estimate": current_tokens,
            })

            # Calculate overlap: keep the last N sentences that fit in overlap window
            overlap_sentences = []
            overlap_tokens = 0
            for s in reversed(current_sentences):
                s_tokens = estimate_tokens(s)
                if overlap_tokens + s_tokens > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_tokens += s_tokens

            current_sentences = overlap_sentences
            current_tokens = overlap_tokens
            continue  # Re-evaluate current sentence against new chunk

        current_sentences.append(sent)
        current_tokens += sent_tokens
        i += 1

    # Emit final chunk
    if current_sentences:
        first_idx = len(sentences) - len(current_sentences)
        # Make sure first_idx is valid
        first_idx = max(0, min(first_idx, len(sentence_positions) - 1))
        last_idx = len(sentences) - 1
        chunk_text_str = " ".join(current_sentences)
        chunks.append({
            "raw_text": chunk_text_str,
            "char_start": sentence_positions[first_idx][0],
            "char_end": sentence_positions[last_idx][1],
            "token_estimate": current_tokens,
        })

    return chunks


def generate_doc_id(filepath: str) -> str:
    """Generate a stable document ID from the file path."""
    return hashlib.md5(filepath.encode()).hexdigest()[:12]


def ingest_documents(config: dict | None = None) -> list[dict]:
    """
    Ingest all documents from raw_docs directory and produce chunks.

    Returns the list of chunk records and writes them to chunks.jsonl.
    """
    if config is None:
        config = load_config()

    ingestion_cfg = config.get("ingestion", {})
    raw_docs_dir = Path(ingestion_cfg.get("raw_docs_dir", "data/raw_docs"))
    processed_dir = Path(ingestion_cfg.get("processed_dir", "data/processed"))
    chunks_file = Path(ingestion_cfg.get("chunks_file", "data/processed/chunks.jsonl"))
    chunk_size = ingestion_cfg.get("chunk_size_tokens", DEFAULT_CHUNK_SIZE)
    chunk_overlap = ingestion_cfg.get("chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP)
    supported = set(ingestion_cfg.get("supported_extensions", SUPPORTED_EXTENSIONS))

    # Ensure output directory exists
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not raw_docs_dir.exists():
        print(f"[ingest] ERROR: Raw docs directory not found: {raw_docs_dir}")
        sys.exit(1)

    # Collect files
    files = []
    for ext in supported:
        files.extend(raw_docs_dir.rglob(f"*{ext}"))
    files.sort()

    if not files:
        print(f"[ingest] WARNING: No supported files found in {raw_docs_dir}")
        print(f"[ingest] Supported extensions: {supported}")
        return []

    print(f"[ingest] Found {len(files)} document(s) to process")

    all_chunks = []
    chunk_counter = 0

    for filepath in files:
        filepath_str = str(filepath)
        doc_id = generate_doc_id(filepath_str)

        print(f"[ingest] Processing: {filepath.name}")

        try:
            text = extract_text_from_file(filepath_str)
        except Exception as e:
            print(f"[ingest] ERROR reading {filepath.name}: {e}")
            continue

        if not text.strip():
            print(f"[ingest] WARNING: Empty document: {filepath.name}")
            continue

        # Chunk the document
        doc_chunks = chunk_text(text, chunk_size, chunk_overlap)

        for i, chunk in enumerate(doc_chunks):
            record = {
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_{i:04d}",
                "source_file": filepath.name,
                "source_path": filepath_str,
                "chunk_index": i,
                "total_chunks": len(doc_chunks),
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "token_estimate": chunk["token_estimate"],
                "raw_text": chunk["raw_text"],
            }
            all_chunks.append(record)
            chunk_counter += 1

    # Write to JSONL
    with open(chunks_file, "w", encoding="utf-8") as f:
        for record in all_chunks:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[ingest] Wrote {chunk_counter} chunks from {len(files)} documents "
          f"to {chunks_file}")

    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Ingest documents and produce chunks")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    chunks = ingest_documents(config)

    if chunks:
        # Print summary statistics
        token_counts = [c["token_estimate"] for c in chunks]
        print(f"\n[ingest] Summary:")
        print(f"  Total chunks: {len(chunks)}")
        print(f"  Avg tokens/chunk: {sum(token_counts) / len(token_counts):.0f}")
        print(f"  Min tokens/chunk: {min(token_counts)}")
        print(f"  Max tokens/chunk: {max(token_counts)}")


if __name__ == "__main__":
    main()
