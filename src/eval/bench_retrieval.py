"""
Retrieval benchmark.

Measures recall@5, recall@10, MRR against a labeled query set, and
throughput at multiple ef_search values.

Usage:
    python src/eval/bench_retrieval.py --pipeline baseline
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# Labeled query set: each entry has a query and expected keywords that
# should appear in the retrieved chunks. For a real evaluation, these
# would be chunk_ids, but keywords are more portable for a sample corpus.
LABELED_QUERIES = [
    {
        "query": "What is the largest planet in the Solar System?",
        "expected_keywords": ["jupiter", "largest"],
    },
    {
        "query": "How many moons does Mars have?",
        "expected_keywords": ["mars", "phobos", "deimos"],
    },
    {
        "query": "What is the hottest planet?",
        "expected_keywords": ["venus", "hottest", "465"],
    },
    {
        "query": "Who discovered Uranus?",
        "expected_keywords": ["uranus", "herschel", "1781"],
    },
    {
        "query": "What is the Great Red Spot?",
        "expected_keywords": ["jupiter", "storm", "red spot"],
    },
    {
        "query": "What are Saturn's rings made of?",
        "expected_keywords": ["saturn", "ring", "ice"],
    },
    {
        "query": "What is the smallest planet?",
        "expected_keywords": ["mercury", "smallest"],
    },
    {
        "query": "Why was Pluto reclassified?",
        "expected_keywords": ["pluto", "dwarf", "2006"],
    },
    {
        "query": "What is the tallest volcano in the Solar System?",
        "expected_keywords": ["olympus", "mons", "mars"],
    },
    {
        "query": "What did the Dawn spacecraft discover?",
        "expected_keywords": ["dawn", "ceres", "sodium carbonate"],
    },
]


def check_retrieval_hit(
    results: list[dict],
    expected_keywords: list[str],
    k: int,
) -> bool:
    """Check if any of the top-k results contain the expected keywords."""
    top_results = results[:k]
    combined_text = " ".join(
        r.get("raw_text", "").lower() for r in top_results
    )
    return all(kw.lower() in combined_text for kw in expected_keywords)


def find_first_hit_rank(
    results: list[dict],
    expected_keywords: list[str],
) -> int | None:
    """Find the rank (1-indexed) of the first result containing all keywords."""
    for i, r in enumerate(results):
        text = r.get("raw_text", "").lower()
        if all(kw.lower() in text for kw in expected_keywords):
            return i + 1
    return None


def run_retrieval_benchmark(config: dict, pipeline_name: str):
    """Run the retrieval benchmark and write results."""
    from src.retrieve import Retriever
    from src.eval.run_record import write_record

    print(f"\n[bench_retrieval] Pipeline: {pipeline_name}")
    print(f"[bench_retrieval] Labeled queries: {len(LABELED_QUERIES)}")

    retriever = Retriever(config)

    # ---- Recall and MRR ----
    hits_at_5 = 0
    hits_at_10 = 0
    reciprocal_ranks = []

    for qi, item in enumerate(LABELED_QUERIES):
        query = item["query"]
        expected = item["expected_keywords"]

        results = retriever.query(query, k=10)

        hit_5 = check_retrieval_hit(results, expected, k=5)
        hit_10 = check_retrieval_hit(results, expected, k=10)
        first_rank = find_first_hit_rank(results, expected)

        if hit_5:
            hits_at_5 += 1
        if hit_10:
            hits_at_10 += 1
        if first_rank is not None:
            reciprocal_ranks.append(1.0 / first_rank)
        else:
            reciprocal_ranks.append(0.0)

        status = "[Y]" if hit_5 else ("[~]" if hit_10 else "[N]")
        print(f"  {status} Q{qi+1}: rank={first_rank or 'miss'} | {query[:50]}...")

    recall_at_5 = hits_at_5 / len(LABELED_QUERIES)
    recall_at_10 = hits_at_10 / len(LABELED_QUERIES)
    mrr = float(np.mean(reciprocal_ranks))

    print(f"\n[bench_retrieval] Recall@5:  {recall_at_5:.2%}")
    print(f"[bench_retrieval] Recall@10: {recall_at_10:.2%}")
    print(f"[bench_retrieval] MRR:       {mrr:.3f}")

    # ---- Throughput at different ef_search values ----
    ef_values = [50, 100, 200]
    throughput_qps = {}

    for ef in ef_values:
        start = time.perf_counter()
        num_queries = 100
        for i in range(num_queries):
            query = LABELED_QUERIES[i % len(LABELED_QUERIES)]["query"]
            retriever.query(query, k=10, ef_search=ef)
        elapsed = time.perf_counter() - start
        qps = num_queries / elapsed
        throughput_qps[str(ef)] = round(qps, 1)
        print(f"  ef_search={ef}: {qps:.1f} queries/sec")

    # Write record
    retrieval = {
        "recall_at_5": round(recall_at_5, 4),
        "recall_at_10": round(recall_at_10, 4),
        "mrr": round(mrr, 4),
        "throughput_qps_at_ef": throughput_qps,
    }

    write_record(
        pipeline_name=pipeline_name,
        retrieval=retrieval,
        config=config,
    )

    # Check acceptance criteria
    if recall_at_5 >= 0.9:
        print(f"\n[bench_retrieval] PASS: recall@5 = {recall_at_5:.0%} >= 90%")
    else:
        print(f"\n[bench_retrieval] FAIL: recall@5 = {recall_at_5:.0%} < 90%")


def main():
    parser = argparse.ArgumentParser(description="Retrieval benchmark")
    parser.add_argument("--pipeline", default="baseline", help="Pipeline name")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    run_retrieval_benchmark(config, args.pipeline)


if __name__ == "__main__":
    main()
