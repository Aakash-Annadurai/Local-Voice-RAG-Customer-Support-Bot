"""
Shared run-record schema and writer for eval/runs/*.json.

All benchmarks (bench_latency, bench_retrieval, bench_quality) merge their
results into one record per pipeline via write_record().

Usage:
    from src.eval.run_record import write_record, read_record
    write_record("baseline", retrieval={...}, generation={...}, ...)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def get_runs_dir(config: dict | None = None) -> Path:
    """Get the eval/runs directory path."""
    if config is None:
        config = load_config()
    runs_dir = Path(config.get("eval", {}).get("runs_dir", "eval/runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    return runs_dir


def get_config_flags(config: dict | None = None) -> dict:
    """Extract optimization flags from config (reserved for future use)."""
    return {}


def read_record(pipeline_name: str, config: dict | None = None) -> dict | None:
    """
    Read a pipeline record from eval/runs/<pipeline_name>.json.
    Returns None if not found.
    """
    runs_dir = get_runs_dir(config)
    record_path = runs_dir / f"{pipeline_name}.json"
    if not record_path.exists():
        return None
    with open(record_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_all_records(config: dict | None = None) -> list[dict]:
    """Read all pipeline records from eval/runs/."""
    runs_dir = get_runs_dir(config)
    records = []
    for p in sorted(runs_dir.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            records.append(json.load(f))
    return records


def write_record(
    pipeline_name: str,
    retrieval: dict | None = None,
    generation: dict | None = None,
    latency_ms: dict | None = None,
    memory_mb: dict | None = None,
    latency_dist_ms: dict | None = None,
    config_flags: dict | None = None,
    config: dict | None = None,
) -> Path:
    """
    Write or update a pipeline run record.

    Merges provided fields into the existing record (if any), so
    bench_latency, bench_retrieval, and bench_quality can each call
    this independently and their results accumulate in one file.

    Re-running overwrites the specific section (latest run wins).

    Args:
        pipeline_name: e.g. "baseline", "baseline+drone"
        retrieval: dict with recall_at_5, recall_at_10, mrr, throughput_qps_at_ef
        generation: dict with grounded_accuracy, hallucination_rate, quality_score
        latency_ms: dict with asr, embed_query, retrieve, llm_generate, tts, total_round_trip
        memory_mb: dict with embedder, llm, asr, tts, index, total_resident_peak
        config_flags: dict with use_drone, use_groupreduce, use_finger
    """
    runs_dir = get_runs_dir(config)
    record_path = runs_dir / f"{pipeline_name}.json"

    # Load existing record if present (merge)
    existing = {}
    if record_path.exists():
        with open(record_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    # Build record
    record = {
        "pipeline_name": pipeline_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_flags": config_flags or existing.get("config_flags", get_config_flags(config)),
        "retrieval": retrieval or existing.get("retrieval", {}),
        "generation": generation or existing.get("generation", {}),
        "latency_ms": latency_ms or existing.get("latency_ms", {}),
        "memory_mb": memory_mb or existing.get("memory_mb", {}),
    }

    if latency_dist_ms is not None:
        record["latency_dist_ms"] = latency_dist_ms
    elif "latency_dist_ms" in existing:
        record["latency_dist_ms"] = existing["latency_dist_ms"]

    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    print(f"[run_record] Wrote record to {record_path}")
    return record_path


def get_schema_version(record: dict) -> int:
    """Return 1 for old schema, 2 for new schema with latency_dist_ms and generation.traces."""
    has_latency_dist = "latency_dist_ms" in record
    has_traces = "traces" in record.get("generation", {})
    if has_latency_dist and has_traces:
        return 2
    return 1
