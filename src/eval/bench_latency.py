"""
Latency benchmark.

Measures per-stage wall-clock time (ASR, embed, retrieve, LLM generate, TTS)
averaged over multiple runs, with mean and stddev.

Usage:
    python src/eval/bench_latency.py --pipeline baseline
    python src/eval/bench_latency.py --pipeline baseline --num-runs 10
"""

import argparse
import time
import sys
from pathlib import Path

import numpy as np
import yaml
import psutil


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# Fixed test queries for reproducible benchmarks
TEST_QUERIES = [
    "What is the largest planet in the Solar System?",
    "How many moons does Mars have?",
    "What is the hottest planet?",
    "Who discovered Uranus?",
    "What is the Great Red Spot?",
    "How far is Neptune from the Sun?",
    "What are Saturn's rings made of?",
    "What is the smallest planet?",
    "Why was Pluto reclassified?",
    "What did the Dawn spacecraft discover on Ceres?",
]


def get_process_memory_mb() -> float:
    """Get current process resident memory in MB."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def run_latency_benchmark(config: dict, pipeline_name: str, num_runs: int = 10):
    """Run the latency benchmark and write results to eval/runs/."""
    from src.retrieve import Retriever
    from src.llm import LLMGenerator
    from src.embed import embed_query
    from src.eval.run_record import write_record

    print(f"\n[bench_latency] Pipeline: {pipeline_name}")
    print(f"[bench_latency] Runs per query: {num_runs}")
    print(f"[bench_latency] Test queries: {len(TEST_QUERIES)}")

    # Initialize components and measure memory
    mem_before = get_process_memory_mb()

    retriever = Retriever(config)
    mem_after_retriever = get_process_memory_mb()

    llm_gen = LLMGenerator(config)
    llm_gen._ensure_loaded()
    mem_after_llm = get_process_memory_mb()

    top_k = config.get("retrieval", {}).get("top_k", 5)

    # Collect latency measurements
    embed_times = []
    retrieve_times = []
    generate_times = []
    total_times = []

    for run in range(num_runs):
        print(f"\n  Run {run + 1}/{num_runs}")

        for qi, query in enumerate(TEST_QUERIES):
            total_start = time.perf_counter()

            # Embed
            embed_start = time.perf_counter()
            query_vec = embed_query(query)
            embed_ms = (time.perf_counter() - embed_start) * 1000
            embed_times.append(embed_ms)

            # Retrieve
            retrieve_start = time.perf_counter()
            results = retriever.query_vector(query_vec, k=top_k)
            retrieve_ms = (time.perf_counter() - retrieve_start) * 1000
            retrieve_times.append(retrieve_ms)

            # Generate
            gen_start = time.perf_counter()
            gen_result = llm_gen.generate(query, results)
            gen_ms = (time.perf_counter() - gen_start) * 1000
            generate_times.append(gen_ms)

            total_ms = (time.perf_counter() - total_start) * 1000
            total_times.append(total_ms)

            if run == 0:
                print(f"    Q{qi+1}: embed={embed_ms:.1f}ms, "
                      f"retrieve={retrieve_ms:.1f}ms, "
                      f"generate={gen_ms:.0f}ms")

    # Compute statistics
    def stats(arr):
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}

    embed_stats = stats(embed_times)
    retrieve_stats = stats(retrieve_times)
    generate_stats = stats(generate_times)
    total_stats = stats(total_times)

    mem_peak = get_process_memory_mb()

    print(f"\n[bench_latency] Results (mean ± std over {num_runs * len(TEST_QUERIES)} measurements):")
    print(f"  Embed:    {embed_stats['mean']:.1f} ± {embed_stats['std']:.1f} ms")
    print(f"  Retrieve: {retrieve_stats['mean']:.1f} ± {retrieve_stats['std']:.1f} ms")
    print(f"  Generate: {generate_stats['mean']:.0f} ± {generate_stats['std']:.0f} ms")
    print(f"  Total:    {total_stats['mean']:.0f} ± {total_stats['std']:.0f} ms")
    print(f"  Memory:   {mem_peak:.0f} MB (peak resident)")

    # Memory breakdown (approximate)
    mem_embedder = mem_after_retriever - mem_before
    mem_llm = mem_after_llm - mem_after_retriever
    mem_index = 0  # Included in embedder measurement

    latency_ms = {
        "asr": 0,  # Not measured in text-only benchmark
        "embed_query": round(embed_stats["mean"], 1),
        "retrieve": round(retrieve_stats["mean"], 1),
        "llm_generate": round(generate_stats["mean"], 1),
        "tts": 0,  # Not measured in text-only benchmark
        "total_round_trip": round(total_stats["mean"], 1),
    }
    
    def dist(arr):
        if not arr:
            return {"min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}
        p = np.percentile(arr, [0, 25, 50, 75, 100], method="linear")
        return {
            "min": round(float(p[0]), 1),
            "p25": round(float(p[1]), 1),
            "median": round(float(p[2]), 1),
            "p75": round(float(p[3]), 1),
            "max": round(float(p[4]), 1)
        }
        
    empty_dist = {"min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}

    latency_dist_ms = {
        "asr": empty_dist,
        "embed_query": dist(embed_times),
        "retrieve": dist(retrieve_times),
        "llm_generate": dist(generate_times),
        "tts": empty_dist,
        "total_round_trip": dist(total_times)
    }

    memory_mb = {
        "embedder": round(mem_embedder, 0),
        "llm": round(mem_llm, 0),
        "asr": 0,
        "tts": 0,
        "index": round(mem_index, 0),
        "total_resident_peak": round(mem_peak, 0),
    }

    write_record(
        pipeline_name=pipeline_name,
        latency_ms=latency_ms,
        memory_mb=memory_mb,
        latency_dist_ms=latency_dist_ms,
        config=config,
    )


def main():
    parser = argparse.ArgumentParser(description="Latency benchmark")
    parser.add_argument("--pipeline", default="baseline", help="Pipeline name for the record")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--num-runs", type=int, default=None, help="Number of benchmark runs")
    args = parser.parse_args()

    config = load_config(args.config)
    num_runs = args.num_runs or config.get("eval", {}).get("bench_num_runs", 10)

    run_latency_benchmark(config, args.pipeline, num_runs)


if __name__ == "__main__":
    main()
