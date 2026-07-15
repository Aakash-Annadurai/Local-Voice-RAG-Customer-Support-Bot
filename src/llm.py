"""
Local LLM generation via llama-cpp-python.

Loads a GGUF model, constructs RAG prompts with retrieved chunks, and
generates grounded answers. Uses the model's own tokenizer for context-
window budget checks (not whitespace estimation).

Usage (as library):
    from src.llm import LLMGenerator
    gen = LLMGenerator()
    answer = gen.generate("What is Mars?", retrieved_chunks)
"""

import os
import re
import sys
import time
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Windows CUDA DLL discovery
# On Windows Python 3.8+, DLL dependencies aren't found via PATH.
# We must explicitly register directories containing NVIDIA CUDA DLLs
# (installed via pip: nvidia-cublas-cu12, nvidia-cuda-runtime-cu12, etc.)
# so that the CUDA-enabled llama.dll can load its dependencies.
# ---------------------------------------------------------------------------
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _site_packages = Path(__file__).resolve().parent.parent  # up from src/
    # Try the standard pip site-packages location
    import site as _site
    for _sp in [_site.getusersitepackages(), *_site.getsitepackages()]:
        _nvidia_dir = Path(_sp) / "nvidia"
        if _nvidia_dir.is_dir():
            for _bin_dir in _nvidia_dir.rglob("bin"):
                if _bin_dir.is_dir():
                    try:
                        os.add_dll_directory(str(_bin_dir))
                    except OSError:
                        pass



# Prompt-injection guard patterns
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?previous", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?previous", re.IGNORECASE),
    re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"override\s+(system|safety)", re.IGNORECASE),
    re.compile(r"pretend\s+(you\s+are|to\s+be)", re.IGNORECASE),
]

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided document chunks. 

Rules:
1. ONLY use information from the provided chunks to answer questions.
2. If the chunks don't contain enough information to answer, say "I don't have enough information in the provided documents to answer that question."
3. Be concise and direct in your answers.
4. When relevant, mention which source document the information comes from.
5. Do not make up or hallucinate information not present in the chunks."""


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def sanitize_chunk(text: str) -> str:
    """
    Lightweight prompt-injection guard.
    Strip or flag lines that look like instructions to the model.
    """
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        flagged = False
        for pattern in INJECTION_PATTERNS:
            if pattern.search(line):
                flagged = True
                break
        if flagged:
            clean_lines.append("[FILTERED: potential prompt injection]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines)


class LLMGenerator:
    """
    RAG-aware LLM generator using llama-cpp-python.

    Loads GGUF model lazily, constructs prompts with retrieved chunks,
    and uses the model's own tokenizer for context-window budget checks.
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()

        self.config = config
        llm_cfg = config.get("models", {}).get("llm", {})

        self._model_path = llm_cfg.get("path", "models/qwen2.5-3b-instruct-q4_k_m.gguf")
        self._n_ctx = llm_cfg.get("n_ctx", 2048)
        self._temperature = llm_cfg.get("temperature", 0.1)
        self._max_tokens = llm_cfg.get("max_tokens", 512)
        self._top_p = llm_cfg.get("top_p", 0.9)
        self._n_gpu_layers = llm_cfg.get("n_gpu_layers", 0)

        # Auto-detect thread count
        n_threads = llm_cfg.get("n_threads", "auto")
        if n_threads == "auto":
            self._n_threads = os.cpu_count() or 4
        else:
            self._n_threads = int(n_threads)

        self._model = None

    def _ensure_loaded(self):
        """Load the GGUF model if not already loaded."""
        if self._model is not None:
            return

        if not Path(self._model_path).exists():
            raise FileNotFoundError(
                f"LLM model not found: {self._model_path}\n"
                "Run 'python download_models.py' first."
            )

        from llama_cpp import Llama

        print(f"[llm] Loading model: {self._model_path}")
        print(f"[llm] n_ctx={self._n_ctx}, n_threads={self._n_threads}, "
              f"n_gpu_layers={self._n_gpu_layers}")

        self._model = Llama(
            model_path=self._model_path,
            n_ctx=self._n_ctx,
            n_threads=self._n_threads,
            n_gpu_layers=self._n_gpu_layers,
            verbose=False,
        )
        print("[llm] Model loaded successfully")

    def _count_tokens(self, text: str) -> int:
        """
        Count tokens using the model's own tokenizer.

        This is the CORRECTED approach from the revised plan — we use
        the real tokenizer for context-budget decisions, not whitespace
        estimation. Subword tokenization typically runs 25-35% higher
        than whitespace word count.
        """
        self._ensure_loaded()
        tokens = self._model.tokenize(text.encode("utf-8"))
        return len(tokens)

    def _build_prompt(
        self,
        query: str,
        chunks: list[dict],
    ) -> list[dict]:
        """
        Build the RAG prompt as a list of chat messages.

        Truncates chunks if they would overflow the context window,
        using the model's real tokenizer for budget checks.
        """
        self._ensure_loaded()

        # Budget: n_ctx - max_tokens (for generation) - overhead
        overhead_tokens = 100  # system prompt formatting overhead
        budget = self._n_ctx - self._max_tokens - overhead_tokens

        # Count system prompt tokens
        system_tokens = self._count_tokens(SYSTEM_PROMPT)

        # Count query tokens
        query_tokens = self._count_tokens(query)

        # Available budget for chunks
        chunk_budget = budget - system_tokens - query_tokens

        if chunk_budget <= 0:
            print("[llm] WARNING: Query alone nearly fills context window. "
                  "No room for chunks.")
            chunk_budget = 0

        # Build chunk context, respecting budget
        chunk_parts = []
        tokens_used = 0
        for i, chunk in enumerate(chunks):
            sanitized = sanitize_chunk(chunk.get("raw_text", ""))
            source = chunk.get("source_file", "unknown")
            score = chunk.get("score", 0.0)

            chunk_str = (
                f"[Chunk {i+1}] (source: {source}, relevance: {score:.2f})\n"
                f"{sanitized}"
            )

            chunk_tokens = self._count_tokens(chunk_str)
            if tokens_used + chunk_tokens > chunk_budget:
                print(f"[llm] Truncating at chunk {i+1}/{len(chunks)} "
                      f"(context budget reached)")
                break

            chunk_parts.append(chunk_str)
            tokens_used += chunk_tokens

        context = "\n\n".join(chunk_parts)

        user_message = (
            f"Here are the relevant document chunks:\n\n"
            f"{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer based only on the information in the chunks above:"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        return messages

    def generate(
        self,
        query: str,
        chunks: list[dict],
    ) -> dict:
        """
        Generate a grounded answer for a query given retrieved chunks.

        Returns a dict with:
            - answer: the generated text
            - tokens_prompt: prompt token count
            - tokens_completion: completion token count
            - latency_ms: generation wall-clock time in milliseconds
        """
        self._ensure_loaded()

        messages = self._build_prompt(query, chunks)

        start_time = time.perf_counter()

        response = self._model.create_chat_completion(
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            top_p=self._top_p,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        answer = response["choices"][0]["message"]["content"].strip()
        usage = response.get("usage", {})

        return {
            "answer": answer,
            "tokens_prompt": usage.get("prompt_tokens", 0),
            "tokens_completion": usage.get("completion_tokens", 0),
            "latency_ms": round(elapsed_ms, 1),
        }

    def judge_grounding(
        self,
        chunks_text: str,
        answer: str,
    ) -> dict:
        """
        LLM-as-judge grounding check (Phase 8 quality benchmark).

        Sends a separate judge prompt to check if the answer relies only
        on information from the provided chunks. Returns:
            - grounded: True/False
            - unsupported_span: string (empty if grounded)
        """
        self._ensure_loaded()

        # Budget-check: truncate chunks_text if it would overflow context
        max_judge_tokens = 200
        overhead = 150  # system + formatting overhead
        budget = self._n_ctx - max_judge_tokens - overhead
        answer_tokens = self._count_tokens(answer)
        available_for_chunks = budget - answer_tokens - 50  # 50 for judge question text

        if available_for_chunks > 0:
            chunks_token_count = self._count_tokens(chunks_text)
            if chunks_token_count > available_for_chunks:
                # Truncate chunks_text by taking roughly the right proportion
                ratio = available_for_chunks / chunks_token_count
                truncate_at = max(100, int(len(chunks_text) * ratio))
                chunks_text = chunks_text[:truncate_at] + "\n[...truncated for context budget...]"

        judge_prompt = (
            f"Given these source chunks:\n\n{chunks_text}\n\n"
            f"Does this answer rely only on information from the chunks? "
            f"Answer YES or NO. If NO, quote the unsupported span.\n\n"
            f"Answer to evaluate:\n{answer}\n\n"
            f"Judgment (YES or NO, then explanation):"
        )

        messages = [
            {"role": "system", "content": "You are an impartial grounding judge. "
             "Evaluate whether answers are supported by source documents."},
            {"role": "user", "content": judge_prompt},
        ]

        response = self._model.create_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=max_judge_tokens,
        )

        judgment = response["choices"][0]["message"]["content"].strip()

        # Parse the judgment
        grounded = judgment.upper().startswith("YES")
        unsupported = ""
        if not grounded:
            # Try to extract the quoted unsupported span
            quote_match = re.search(r'"([^"]+)"', judgment)
            if quote_match:
                unsupported = quote_match.group(1)
            else:
                # Take everything after NO
                parts = judgment.split("\n", 1)
                if len(parts) > 1:
                    unsupported = parts[1].strip()

        return {
            "grounded": grounded,
            "unsupported_span": unsupported,
            "raw_judgment": judgment,
        }


def load_llm(config: dict | None = None) -> LLMGenerator:
    """Convenience function to create and load an LLMGenerator."""
    gen = LLMGenerator(config)
    gen._ensure_loaded()
    return gen


def main():
    """Interactive LLM demo with mock chunks."""
    gen = LLMGenerator()

    # Demo with a simple query and mock chunks
    mock_chunks = [
        {
            "raw_text": "Mars is the fourth planet from the Sun. It is known as the Red Planet.",
            "source_file": "sample.md",
            "score": 0.95,
        }
    ]

    print("\n[llm] Interactive LLM demo. Type 'quit' to exit.\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        result = gen.generate(query, mock_chunks)
        print(f"\nAnswer: {result['answer']}")
        print(f"(prompt_tokens={result['tokens_prompt']}, "
              f"completion_tokens={result['tokens_completion']}, "
              f"latency={result['latency_ms']:.0f}ms)\n")


if __name__ == "__main__":
    main()
