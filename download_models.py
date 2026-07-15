"""
Model download helper.

Downloads required model files into models/ via huggingface_hub.

Usage:
    python download_models.py
    python download_models.py --config config.yaml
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


def download_gguf_model(config: dict):
    """Download the LLM GGUF model from Hugging Face."""
    from huggingface_hub import hf_hub_download

    llm_cfg = config.get("models", {}).get("llm", {})
    repo_id = llm_cfg.get("repo_id", "Qwen/Qwen2.5-3B-Instruct-GGUF")
    filename = llm_cfg.get("filename", "qwen2.5-3b-instruct-q4_k_m.gguf")
    local_path = Path(llm_cfg.get("path", f"models/{filename}"))

    if local_path.exists():
        print(f"[download] LLM model already exists: {local_path}")
        return

    print(f"[download] Downloading LLM: {repo_id}/{filename}")
    print(f"[download] This may take a while (~2 GB)...")

    local_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_path.parent),
        local_dir_use_symlinks=False,
    )

    # Move to expected path if needed
    dl_path = Path(downloaded)
    if dl_path != local_path and dl_path.exists():
        dl_path.rename(local_path)

    print(f"[download] LLM model saved to: {local_path}")
    print(f"[download] Size: {local_path.stat().st_size / (1024**3):.2f} GB")


def download_piper_model(config: dict):
    """Download Piper TTS voice model."""
    from huggingface_hub import hf_hub_download

    tts_cfg = config.get("models", {}).get("tts", {})
    model_path = Path(tts_cfg.get("model_path", "models/en_US-lessac-medium.onnx"))
    config_path = Path(tts_cfg.get("config_path", "models/en_US-lessac-medium.onnx.json"))

    piper_repo = "rhasspy/piper-voices"
    # The path within the HF repo
    voice_dir = "en/en_US/lessac/medium"

    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        print(f"[download] Downloading Piper voice model...")
        try:
            hf_hub_download(
                repo_id=piper_repo,
                filename=f"{voice_dir}/en_US-lessac-medium.onnx",
                local_dir="models",
                local_dir_use_symlinks=False,
            )
            # Move to expected flat path
            nested = Path(f"models/{voice_dir}/en_US-lessac-medium.onnx")
            if nested.exists() and nested != model_path:
                nested.rename(model_path)
                # Clean up nested dirs
                try:
                    nested.parent.rmdir()
                except OSError:
                    pass
            print(f"[download] Piper model saved to: {model_path}")
        except Exception as e:
            print(f"[download] WARNING: Could not download Piper model: {e}")
            print("[download] TTS will fall back to pyttsx3")
    else:
        print(f"[download] Piper model already exists: {model_path}")

    if not config_path.exists():
        print(f"[download] Downloading Piper config...")
        try:
            hf_hub_download(
                repo_id=piper_repo,
                filename=f"{voice_dir}/en_US-lessac-medium.onnx.json",
                local_dir="models",
                local_dir_use_symlinks=False,
            )
            nested = Path(f"models/{voice_dir}/en_US-lessac-medium.onnx.json")
            if nested.exists() and nested != config_path:
                nested.rename(config_path)
            print(f"[download] Piper config saved to: {config_path}")
        except Exception as e:
            print(f"[download] WARNING: Could not download Piper config: {e}")
    else:
        print(f"[download] Piper config already exists: {config_path}")


def download_whisper_model(config: dict):
    """
    Pre-download the faster-whisper model.
    faster-whisper auto-downloads on first use, but we do it explicitly
    here for visibility and to verify it works.
    """
    asr_cfg = config.get("models", {}).get("asr", {})
    model_size = asr_cfg.get("model_size", "base")
    compute_type = asr_cfg.get("compute_type", "int8")

    print(f"[download] Pre-downloading faster-whisper model: {model_size}")
    print(f"[download] (This triggers the auto-download from HuggingFace)")

    try:
        from faster_whisper import WhisperModel
        # This will download the model if not cached
        model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
        del model  # Free memory
        print(f"[download] Whisper {model_size} model ready")
    except Exception as e:
        print(f"[download] WARNING: Could not pre-download Whisper model: {e}")
        print("[download] It will be downloaded on first use instead.")


def download_embedder(config: dict):
    """
    Pre-download the sentence-transformer model.
    sentence-transformers auto-downloads on first use.
    """
    model_cfg = config.get("models", {}).get("embedder", {})
    model_name = model_cfg.get("model_name", "all-MiniLM-L6-v2")

    print(f"[download] Pre-downloading embedder: {model_name}")

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        del model
        print(f"[download] Embedder {model_name} ready")
    except Exception as e:
        print(f"[download] WARNING: Could not pre-download embedder: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download model files")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM download")
    parser.add_argument("--skip-tts", action="store_true", help="Skip TTS download")
    parser.add_argument("--skip-asr", action="store_true", help="Skip ASR download")
    parser.add_argument("--skip-embedder", action="store_true", help="Skip embedder download")
    args = parser.parse_args()

    config = load_config(args.config)

    print("=" * 60)
    print("Local Voice RAG Bot — Model Download")
    print("=" * 60)

    if not args.skip_embedder:
        download_embedder(config)
        print()

    if not args.skip_llm:
        download_gguf_model(config)
        print()

    if not args.skip_asr:
        download_whisper_model(config)
        print()

    if not args.skip_tts:
        download_piper_model(config)
        print()

    print("=" * 60)
    print("[download] All downloads complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
