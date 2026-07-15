"""
TTS (Text-to-Speech) via Piper with pyttsx3 fallback.

Synthesizes text to audio and plays through speakers via sounddevice.

Usage (as library):
    from src.tts import TTSEngine
    engine = TTSEngine()
    engine.speak("Hello, world!")
"""

import io
import time
import wave
from pathlib import Path

import numpy as np
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


class TTSEngine:
    """
    Text-to-speech engine with Piper (primary) and pyttsx3 (fallback).
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()

        self.config = config
        tts_cfg = config.get("models", {}).get("tts", {})

        self._model_path = tts_cfg.get("model_path", "models/en_US-lessac-medium.onnx")
        self._config_path = tts_cfg.get("config_path", "models/en_US-lessac-medium.onnx.json")
        self._use_piper = tts_cfg.get("use_piper", True)

        self._piper_voice = None
        self._pyttsx_engine = None
        self._sample_rate = 22050  # Default, updated from Piper model config
        self._using_piper = False

    def _ensure_loaded(self):
        """Load TTS engine (Piper or pyttsx3 fallback)."""
        if self._piper_voice is not None or self._pyttsx_engine is not None:
            return

        if self._use_piper:
            try:
                self._load_piper()
                return
            except Exception as e:
                print(f"[tts] Piper loading failed: {e}")
                print("[tts] Falling back to pyttsx3...")

        self._load_pyttsx3()

    def _load_piper(self):
        """Load Piper voice model."""
        if not Path(self._model_path).exists():
            raise FileNotFoundError(
                f"Piper model not found: {self._model_path}\n"
                "Run 'python download_models.py' first."
            )

        from piper.voice import PiperVoice

        print(f"[tts] Loading Piper voice: {self._model_path}")
        self._piper_voice = PiperVoice.load(
            self._model_path,
            config_path=self._config_path if Path(self._config_path).exists() else None,
        )
        self._using_piper = True

        # Get sample rate from the voice config
        if hasattr(self._piper_voice, "config") and self._piper_voice.config:
            sr = getattr(self._piper_voice.config, "sample_rate", None)
            if sr:
                self._sample_rate = sr
        print(f"[tts] Piper loaded (sample_rate={self._sample_rate})")

    def _load_pyttsx3(self):
        """Load pyttsx3 fallback engine."""
        import pyttsx3
        print("[tts] Loading pyttsx3 fallback engine")
        self._pyttsx_engine = pyttsx3.init()
        self._pyttsx_engine.setProperty("rate", 160)
        self._using_piper = False
        print("[tts] pyttsx3 loaded")

    def synthesize(self, text: str) -> dict:
        """
        Synthesize text to audio.

        Returns a dict with:
            - audio: numpy float32 array (None if using pyttsx3)
            - sample_rate: sample rate
            - latency_ms: synthesis time
            - engine: 'piper' or 'pyttsx3'
        """
        self._ensure_loaded()

        start_time = time.perf_counter()

        if self._using_piper:
            audio = self._synthesize_piper(text)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return {
                "audio": audio,
                "sample_rate": self._sample_rate,
                "latency_ms": round(elapsed_ms, 1),
                "engine": "piper",
            }
        else:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return {
                "audio": None,
                "sample_rate": 0,
                "latency_ms": round(elapsed_ms, 1),
                "engine": "pyttsx3",
            }

    def _synthesize_piper(self, text: str) -> np.ndarray:
        """Synthesize using Piper, returning a float32 numpy array."""
        chunks = list(self._piper_voice.synthesize(text))
        if not chunks:
            return np.array([], dtype=np.float32)
            
        audio_bytes = b"".join(chunk.audio_int16_bytes for chunk in chunks)
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0

        return audio_float

    def speak(self, text: str) -> dict:
        """
        Synthesize and play text through speakers.

        Returns timing information:
            - synthesis_ms: time to synthesize
            - playback_ms: time for playback to start
            - total_ms: total time from text to audio-start
            - engine: 'piper' or 'pyttsx3'
        """
        self._ensure_loaded()

        synth_start = time.perf_counter()

        if self._using_piper:
            result = self.synthesize(text)
            synth_ms = result["latency_ms"]

            import sounddevice as sd

            play_start = time.perf_counter()
            sd.play(result["audio"], result["sample_rate"])
            play_ms = (time.perf_counter() - play_start) * 1000

            # Wait for playback to finish
            sd.wait()

            total_ms = (time.perf_counter() - synth_start) * 1000

            return {
                "synthesis_ms": synth_ms,
                "playback_ms": round(play_ms, 1),
                "total_ms": round(total_ms, 1),
                "engine": "piper",
            }
        else:
            # pyttsx3 handles both synthesis and playback
            self._pyttsx_engine.say(text)
            self._pyttsx_engine.runAndWait()

            total_ms = (time.perf_counter() - synth_start) * 1000

            return {
                "synthesis_ms": round(total_ms, 1),
                "playback_ms": 0,
                "total_ms": round(total_ms, 1),
                "engine": "pyttsx3",
            }

    def speak_async(self, text: str) -> dict:
        """
        Synthesize and start playing without waiting for completion.

        Returns immediately after audio starts playing.
        Only works with Piper; pyttsx3 always blocks.
        """
        self._ensure_loaded()

        synth_start = time.perf_counter()

        if self._using_piper:
            result = self.synthesize(text)
            synth_ms = result["latency_ms"]

            import sounddevice as sd

            sd.play(result["audio"], result["sample_rate"])

            total_ms = (time.perf_counter() - synth_start) * 1000

            return {
                "synthesis_ms": synth_ms,
                "total_ms": round(total_ms, 1),
                "engine": "piper",
            }
        else:
            return self.speak(text)


def main():
    """Interactive TTS demo."""
    engine = TTSEngine()

    print("\n[tts] Interactive TTS demo. Type 'quit' to exit.\n")
    while True:
        text = input("Text to speak: ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue

        result = engine.speak(text)
        print(f"  (engine={result['engine']}, "
              f"synthesis={result['synthesis_ms']:.0f}ms, "
              f"total={result['total_ms']:.0f}ms)")
        print()


if __name__ == "__main__":
    main()
