"""
Baseline benchmark report.

Reads eval/runs/baseline.json and prints a summary of latency,
memory, retrieval quality, and generation quality metrics.

Usage:
    python src/eval/gate_check.py
    python src/eval/gate_check.py --config config.yaml

Exit codes:
    0 = Report printed successfully
    2 = Error (no baseline record found)
"""

import argparse
import sys
from pathlib import Path

import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def run_report(config: dict) -> int:
    """
    Print a summary of baseline benchmark results.

    Returns:
        0: Report printed successfully
        2: Error (no baseline record)
    """
    from .run_record import read_record

    print("=" * 60)
    print("Baseline Benchmark Report")
    print("=" * 60)

    # Read baseline record
    baseline = read_record("baseline", config)

    if baseline is None:
        print("\nERROR: No baseline record found at eval/runs/baseline.json")
        print("Run the benchmark suite first:")
        print("  python -m src.eval.bench_latency --pipeline baseline")
        return 2

    latency = baseline.get("latency_ms", {})
    llm_latency = latency.get("llm_generate", 0)
    total_latency = latency.get("total_round_trip", 0)

    print(f"\nLatency:")
    print(f"  LLM generate:         {llm_latency:.0f} ms")
    print(f"  Total round-trip:     {total_latency:.0f} ms")

    # Memory check
    memory = baseline.get("memory_mb", {})
    total_mem = memory.get("total_resident_peak", 0)
    print(f"\nMemory:")
    print(f"  Peak resident:        {total_mem:.0f} MB")

    # Retrieval quality
    retrieval = baseline.get("retrieval", {})
    recall5 = retrieval.get("recall_at_5", 0)
    print(f"\nRetrieval:")
    print(f"  Recall@5:             {recall5:.0%}")

    # Generation quality
    generation = baseline.get("generation", {})
    quality = generation.get("quality_score", 0)
    grounded = generation.get("grounded_accuracy", 0)
    print(f"\nGeneration:")
    print(f"  Quality score:        {quality:.0%}")
    print(f"  Grounded accuracy:    {grounded:.0%}")

    print()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Baseline benchmark report")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    exit_code = run_report(config)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
