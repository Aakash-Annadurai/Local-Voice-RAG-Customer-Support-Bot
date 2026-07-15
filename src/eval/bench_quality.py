"""
Quality benchmark with LLM-as-judge grounding check.

Runs a fixed Q&A set through the full pipeline and uses an LLM-as-judge
prompt to evaluate whether answers are grounded in retrieved chunks
(replacing the v1 substring-overlap heuristic).

Usage:
    python src/eval/bench_quality.py --pipeline baseline
"""

import argparse
import time
from pathlib import Path

import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# Fixed Q&A set for quality evaluation
# "expected_answer_keywords" are used as a simple accuracy check
QA_SET = [
    {
        "question": "What is the largest planet in the Solar System?",
        "expected_answer_keywords": ["jupiter"],
    },
    {
        "question": "What are the names of Mars's moons?",
        "expected_answer_keywords": ["phobos", "deimos"],
    },
    {
        "question": "What temperature can Venus's surface reach?",
        "expected_answer_keywords": ["465"],
    },
    {
        "question": "Who discovered Uranus and when?",
        "expected_answer_keywords": ["herschel", "1781"],
    },
    {
        "question": "What is Jupiter's Great Red Spot?",
        "expected_answer_keywords": ["storm"],
    },
    {
        "question": "What are Saturn's rings made of?",
        "expected_answer_keywords": ["ice", "rock"],
    },
    {
        "question": "What is the smallest planet in the Solar System?",
        "expected_answer_keywords": ["mercury"],
    },
    {
        "question": "When was Pluto reclassified as a dwarf planet?",
        "expected_answer_keywords": ["2006"],
    },
    {
        "question": "What is the tallest volcano in the Solar System?",
        "expected_answer_keywords": ["olympus mons"],
    },
    {
        "question": "What did the Dawn spacecraft find on Ceres?",
        "expected_answer_keywords": ["sodium carbonate"],
    },
    {
        "question": "How many known moons does Jupiter have?",
        "expected_answer_keywords": ["95"],
    },
    {
        "question": "What is special about Titan, Saturn's moon?",
        "expected_answer_keywords": ["atmosphere"],
    },
    {
        "question": "What is Uranus's axial tilt?",
        "expected_answer_keywords": ["98"],
    },
    {
        "question": "What are the wind speeds on Neptune?",
        "expected_answer_keywords": ["2,100", "2100"],
    },
    {
        "question": "What is unusual about Triton's orbit?",
        "expected_answer_keywords": ["opposite"],
    },
    {
        "question": "What spacecraft visited Pluto?",
        "expected_answer_keywords": ["new horizons"],
    },
    {
        "question": "Is Eris more massive than Pluto?",
        "expected_answer_keywords": ["more massive"],
    },
    {
        "question": "Where is Ceres located?",
        "expected_answer_keywords": ["asteroid belt"],
    },
    {
        "question": "What protects Earth from solar radiation?",
        "expected_answer_keywords": ["magnetic field"],
    },
    {
        "question": "What are the four Galilean moons of Jupiter?",
        "expected_answer_keywords": ["io", "europa", "ganymede", "callisto"],
    },
]


def run_quality_benchmark(config: dict, pipeline_name: str):
    """Run the quality benchmark with LLM-as-judge grounding."""
    from src.retrieve import Retriever
    from src.llm import LLMGenerator
    from src.eval.run_record import write_record

    print(f"\n[bench_quality] Pipeline: {pipeline_name}")
    print(f"[bench_quality] Q&A set size: {len(QA_SET)}")

    retriever = Retriever(config)
    llm_gen = LLMGenerator(config)
    top_k = config.get("retrieval", {}).get("top_k", 5)

    grounded_count = 0
    hallucination_count = 0
    accurate_count = 0
    total = len(QA_SET)

    results_log = []

    for qi, item in enumerate(QA_SET):
        question = item["question"]
        expected = item["expected_answer_keywords"]

        print(f"\n  Q{qi+1}: {question}")

        # Retrieve
        chunks = retriever.query(question, k=top_k)

        # Generate
        gen_result = llm_gen.generate(question, chunks)
        answer = gen_result["answer"]

        print(f"  A: {answer[:120]}...")

        # Check accuracy (keyword-based)
        answer_lower = answer.lower()
        is_accurate = any(kw.lower() in answer_lower for kw in expected)
        if is_accurate:
            accurate_count += 1

        # LLM-as-judge grounding check
        chunks_text = "\n\n".join(
            f"[Chunk {i+1}] {c['raw_text']}" for i, c in enumerate(chunks)
        )
        judge_result = llm_gen.judge_grounding(chunks_text, answer)

        if judge_result["grounded"]:
            grounded_count += 1
            print(f"  [Y] Grounded, accurate={is_accurate}")
        else:
            hallucination_count += 1
            print(f"  [N] Not grounded: {judge_result['unsupported_span'][:80]}")

        results_log.append({
            "question": question,
            "answer": answer,
            "verdict": "grounded" if judge_result["grounded"] else "hallucinated",
            "unsupported_span": judge_result.get("unsupported_span", ""),
            "retrieved_chunks": [
                {
                    "chunk_id": str(c.get("id", i)),
                    "source_file": c.get("metadata", {}).get("source", f"chunk_{i}"),
                    "relevance_score": float(c.get("score", 0.0)),
                    "chunk_text": c.get("raw_text", "")
                }
                for i, c in enumerate(chunks)
            ]
        })

    # Compute metrics
    grounded_accuracy = grounded_count / total
    hallucination_rate = hallucination_count / total
    accuracy = accurate_count / total

    # Quality score: weighted combination of grounding and accuracy
    quality_score = 0.6 * grounded_accuracy + 0.4 * accuracy

    print(f"\n[bench_quality] Results:")
    print(f"  Grounded accuracy:  {grounded_accuracy:.2%} ({grounded_count}/{total})")
    print(f"  Hallucination rate: {hallucination_rate:.2%} ({hallucination_count}/{total})")
    print(f"  Keyword accuracy:   {accuracy:.2%} ({accurate_count}/{total})")
    print(f"  Quality score:      {quality_score:.2%}")

    generation = {
        "grounded_accuracy": round(grounded_accuracy, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "quality_score": round(quality_score, 4),
        "traces": results_log,
    }

    write_record(
        pipeline_name=pipeline_name,
        generation=generation,
        config=config,
    )


def main():
    parser = argparse.ArgumentParser(description="Quality benchmark")
    parser.add_argument("--pipeline", default="baseline", help="Pipeline name")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    run_quality_benchmark(config, args.pipeline)


if __name__ == "__main__":
    main()
