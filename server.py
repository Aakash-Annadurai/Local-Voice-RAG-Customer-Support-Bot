# -*- coding: utf-8 -*-
"""
Web server for Voice RAG Assistant.

Serves the SPA frontend and exposes API endpoints that bridge to the
existing src/ pipeline modules.

Usage:
    python server.py
    python server.py --port 5000 --debug
"""
import sys, io
import os
# Force UTF-8 everywhere before any other imports
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import io
import json
import os
import tempfile
import time
import traceback
import wave
from pathlib import Path

import numpy as np
import yaml
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS


def _safe_print_exc():
    """Print traceback safely on Windows cp1252 terminals."""
    tb = traceback.format_exc()
    try:
        with open('server_crash.log', 'a', encoding='utf-8') as f:
            import datetime
            f.write(f'\n--- {datetime.datetime.now()} ---\n')
            f.write(tb + '\n')
    except Exception:
        pass
    try:
        sys.stderr.write(tb + '\n')
    except Exception:
        sys.stderr.write(tb.encode('ascii', errors='replace').decode('ascii') + '\n')

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)


@app.errorhandler(Exception)
def handle_exception(e):
    """Catch-all: always return JSON so the browser never sees the HTML 500 page."""
    _safe_print_exc()
    return jsonify({"error": str(e)}), 500

CONFIG_PATH = "config.yaml"

def load_config():
    p = Path(CONFIG_PATH)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

# Lazy-loaded singletons
_retriever = None
_llm_gen = None
_asr_engine = None
_tts_engine = None


def get_retriever():
    global _retriever
    if _retriever is None:
        from src.retrieve import Retriever
        _retriever = Retriever(load_config())
    return _retriever


def get_llm():
    global _llm_gen
    if _llm_gen is None:
        from src.llm import LLMGenerator
        _llm_gen = LLMGenerator(load_config())
    return _llm_gen


def get_asr():
    global _asr_engine
    if _asr_engine is None:
        from src.asr import ASREngine
        _asr_engine = ASREngine(load_config())
    return _asr_engine


def get_tts():
    global _tts_engine
    if _tts_engine is None:
        from src.tts import TTSEngine
        _tts_engine = TTSEngine(load_config())
    return _tts_engine


# ---------------------------------------------------------------------------
# Static file routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


# ---------------------------------------------------------------------------
# API: Query (text-based RAG pipeline)
# ---------------------------------------------------------------------------
@app.route("/api/query", methods=["POST"])
def api_query():
    """Run the full RAG pipeline: embed → retrieve → generate."""
    try:
        data = request.get_json()
        query = data.get("query", "").strip()
        if not query:
            return jsonify({"error": "Empty query"}), 400

        config = load_config()
        top_k = config.get("retrieval", {}).get("top_k", 5)
        timings = {}

        # Retrieve
        t0 = time.perf_counter()
        retriever = get_retriever()
        results = retriever.query(query, k=top_k)
        timings["retrieve"] = round((time.perf_counter() - t0) * 1000, 1)

        # Generate
        t0 = time.perf_counter()
        llm = get_llm()
        gen_result = llm.generate(query, results)
        timings["generate"] = round((time.perf_counter() - t0) * 1000, 1)

        timings["total"] = round(timings["retrieve"] + timings["generate"], 1)

        return jsonify({
            "answer": gen_result["answer"],
            "chunks": [
                {
                    "source_file": r.get("source_file", ""),
                    "raw_text": r.get("raw_text", ""),
                    "score": r.get("score", 0),
                    "rank": r.get("rank", 0),
                }
                for r in results
            ],
            "latency": timings,
            "tokens": {
                "prompt": gen_result.get("tokens_prompt", 0),
                "completion": gen_result.get("tokens_completion", 0),
            },
        })
    except Exception as e:
        _safe_print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: Transcribe (ASR)
# ---------------------------------------------------------------------------
@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    """Transcribe uploaded audio via faster-whisper."""
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files["audio"]

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            audio_file.save(tmp_path)

        try:
            asr = get_asr()
            result = asr.transcribe_file(tmp_path)
            return jsonify({
                "text": result["text"],
                "language": result.get("language", "en"),
                "latency_ms": result.get("latency_ms", 0),
            })
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    except Exception as e:
        _safe_print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: TTS
# ---------------------------------------------------------------------------
@app.route("/api/tts", methods=["POST"])
def api_tts():
    """Synthesize text to speech, return WAV audio."""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "Empty text"}), 400

        tts = get_tts()
        result = tts.synthesize(text)

        if result["audio"] is not None:
            # Convert to WAV bytes
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(result["sample_rate"])
                audio_int16 = (result["audio"] * 32767).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())
            buf.seek(0)

            return send_file(
                buf,
                mimetype="audio/wav",
                as_attachment=False,
                download_name="speech.wav",
            )
        else:
            return jsonify({"error": "TTS engine returned no audio (pyttsx3 fallback does not support streaming)"}), 501

    except Exception as e:
        _safe_print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# API: System status
# ---------------------------------------------------------------------------
@app.route("/api/status", methods=["GET"])
def api_status():
    """Return system status: memory, model states, index stats."""
    try:
        import psutil
        process = psutil.Process()
        mem = process.memory_info()

        config = load_config()
        index_path = Path(config.get("index", {}).get("path", "index/hnsw.bin"))

        return jsonify({
            "memory_mb": round(mem.rss / (1024 * 1024), 1),
            "llm_loaded": _llm_gen is not None and _llm_gen._model is not None,
            "retriever_loaded": _retriever is not None and _retriever._index is not None,
            "asr_loaded": _asr_engine is not None,
            "tts_loaded": _tts_engine is not None,
            "llm_model": config.get("models", {}).get("llm", {}).get("path", ""),
        })
    except Exception as e:
        _safe_print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Model Pre-warming
# ---------------------------------------------------------------------------
def warmup():
    """Pre-load all models so the first query is fast."""
    import time as _t
    print("\n  [warmup] Pre-loading models (one-time)...")

    t0 = _t.perf_counter()

    # 1. Retriever (loads embedding model + HNSW index + chunk lookup)
    print("  [warmup] Loading embedder + HNSW index...")
    r = get_retriever()
    r._ensure_loaded()
    # Also pre-load the sentence-transformers model by doing a dummy embed
    from src.embed import load_embedder
    config = load_config()
    model_name = config.get("models", {}).get("embedder", {}).get("model_name", "all-MiniLM-L6-v2")
    load_embedder(model_name)
    t1 = _t.perf_counter()
    print(f"  [warmup] Embedder + index ready ({t1 - t0:.1f}s)")

    # 2. LLM (loads GGUF into RAM/VRAM)
    print("  [warmup] Loading LLM...")
    llm = get_llm()
    llm._ensure_loaded()
    t2 = _t.perf_counter()
    print(f"  [warmup] LLM ready ({t2 - t1:.1f}s)")

    print(f"  [warmup] All models loaded in {t2 - t0:.1f}s\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Voice RAG Assistant — Web Server")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--no-warmup", action="store_true", help="Skip model pre-loading")
    args = parser.parse_args()

    global CONFIG_PATH
    CONFIG_PATH = args.config

    print("\n========================================================")
    print("    Voice RAG Assistant                                ")
    print("========================================================")
    print(f"\n  Server: http://{args.host}:{args.port}")
    print(f"  Config: {args.config}")

    if not args.no_warmup:
        warmup()
    else:
        print("  [warmup] Skipped (--no-warmup)\n")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=False)


if __name__ == "__main__":
    main()

