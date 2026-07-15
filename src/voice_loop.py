"""
Voice loop integration.

Orchestrates: listen → ASR → embed query → retrieve → build prompt →
generate → TTS → speak. Logs per-stage latency on every turn.

Usage:
    python src/voice_loop.py              # Full voice mode
    python src/voice_loop.py --text-only  # Text-only mode (no mic/speaker)
"""

import argparse
import time
import sys
from pathlib import Path

import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


EXIT_KEYWORDS = {"quit", "exit", "stop", "bye", "goodbye"}


def print_divider(char: str = "─", length: int = 60):
    print(char * length)


def format_ms(ms: float) -> str:
    """Format milliseconds nicely."""
    if ms < 1000:
        return f"{ms:.0f}ms"
    return f"{ms / 1000:.1f}s"


def run_voice_loop(config: dict, text_only: bool = False):
    """
    Main voice loop: listen → ASR → retrieve → generate → TTS → speak.
    """
    from src.retrieve import Retriever
    from src.llm import LLMGenerator
    from src.tts import TTSEngine

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║         Local Voice RAG Bot                         ║")
    print("║         Consumer Hardware Edition                   ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # Initialize components
    print("[voice_loop] Initializing components...")

    retriever = Retriever(config)
    llm_gen = LLMGenerator(config)

    asr_engine = None
    tts_engine = None

    if not text_only:
        from src.asr import ASREngine
        asr_engine = ASREngine(config)
        tts_engine = TTSEngine(config)

    top_k = config.get("retrieval", {}).get("top_k", 5)

    print("[voice_loop] Ready!\n")

    if text_only:
        print("Mode: TEXT-ONLY (type questions, read answers)")
        print("Type 'quit', 'exit', or 'stop' to end.\n")
    else:
        print("Mode: VOICE (speak questions, hear answers)")
        print("Say 'quit', 'exit', or 'stop' to end.\n")

    turn = 0
    while True:
        turn += 1
        print_divider("═")
        print(f"Turn {turn}")
        print_divider()

        latency = {}
        total_start = time.perf_counter()

        # ---- Stage 1: ASR / Text Input ----
        if text_only:
            try:
                query = input("\n❓ Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[voice_loop] Goodbye!")
                break

            if not query:
                continue
            latency["asr"] = 0
        else:
            print("\n🎙️  Listening...")
            asr_start = time.perf_counter()
            asr_result = asr_engine.listen_and_transcribe()
            latency["asr"] = (time.perf_counter() - asr_start) * 1000

            query = asr_result.get("text", "").strip()
            if not query:
                print("   (no speech detected)")
                continue

            print(f"\n📝 Transcription: {query}")
            print(f"   ASR latency: {format_ms(latency['asr'])}")

        # Check for exit
        if query.lower() in EXIT_KEYWORDS:
            print("\n[voice_loop] Goodbye!")
            if not text_only and tts_engine:
                tts_engine.speak("Goodbye!")
            break

        # ---- Stage 2: Retrieve ----
        print(f"\n🔍 Retrieving top-{top_k} chunks...")
        retrieve_start = time.perf_counter()
        results = retriever.query(query, k=top_k)
        latency["retrieve"] = (time.perf_counter() - retrieve_start) * 1000

        # The retriever internally embeds the query, so embed time is included
        # in retrieve time. We log it as a combined "embed+retrieve" stage.
        latency["embed_query"] = 0  # Embedded inside retriever.query()

        print(f"   Retrieved {len(results)} chunks ({format_ms(latency['retrieve'])})")
        for r in results:
            snippet = r["raw_text"][:80].replace("\n", " ")
            print(f"   [{r['rank']}] score={r['score']:.3f} | {snippet}...")

        # ---- Stage 3: LLM Generate ----
        print(f"\n🤖 Generating answer...")
        gen_start = time.perf_counter()
        gen_result = llm_gen.generate(query, results)
        latency["llm_generate"] = (time.perf_counter() - gen_start) * 1000

        answer = gen_result["answer"]
        print(f"\n💡 Answer: {answer}")
        print(f"   Generation: {format_ms(latency['llm_generate'])} "
              f"({gen_result['tokens_prompt']}→{gen_result['tokens_completion']} tokens)")

        # ---- Stage 4: TTS ----
        if not text_only and tts_engine:
            print(f"\n🔊 Speaking...")
            tts_start = time.perf_counter()
            tts_result = tts_engine.speak(answer)
            latency["tts"] = (time.perf_counter() - tts_start) * 1000
            print(f"   TTS: {format_ms(latency['tts'])} ({tts_result['engine']})")
        else:
            latency["tts"] = 0

        # ---- Summary ----
        total_ms = (time.perf_counter() - total_start) * 1000
        latency["total_round_trip"] = total_ms

        print_divider()
        print(f"⏱️  Latency breakdown:")
        print(f"   ASR:      {format_ms(latency['asr'])}")
        print(f"   Retrieve: {format_ms(latency['retrieve'])}")
        print(f"   LLM:      {format_ms(latency['llm_generate'])}")
        print(f"   TTS:      {format_ms(latency['tts'])}")
        print(f"   TOTAL:    {format_ms(total_ms)}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Local Voice RAG Bot — Voice Loop"
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Text-only mode: type questions instead of speaking",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_voice_loop(config, text_only=args.text_only)


if __name__ == "__main__":
    main()
