"""
ASR (Automatic Speech Recognition) via faster-whisper.

Records microphone audio with silence-based endpointing and transcribes
using faster-whisper with int8 compute on CPU.

Usage (as library):
    from src.asr import ASREngine
    engine = ASREngine()
    text = engine.listen_and_transcribe()
"""

import time
import io
import wave
import tempfile
from pathlib import Path

import numpy as np
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


class ASREngine:
    """
    Speech-to-text engine using faster-whisper.

    Records from the microphone with silence-based endpointing,
    then transcribes the audio.
    """

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()

        self.config = config
        asr_cfg = config.get("models", {}).get("asr", {})
        voice_cfg = config.get("voice", {})

        self._model_size = asr_cfg.get("model_size", "base")
        self._compute_type = asr_cfg.get("compute_type", "int8")
        self._language = asr_cfg.get("language", "en")
        self._beam_size = asr_cfg.get("beam_size", 5)

        self._sample_rate = voice_cfg.get("sample_rate", 16000)
        self._channels = voice_cfg.get("channels", 1)
        self._silence_threshold = voice_cfg.get("silence_threshold_rms", 0.01)
        self._silence_duration = voice_cfg.get("silence_duration_s", 1.5)
        self._max_utterance = voice_cfg.get("max_utterance_s", 30)

        self._model = None

    def _ensure_loaded(self):
        """Load the faster-whisper model if not already loaded."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel

        print(f"[asr] Loading faster-whisper model: {self._model_size} "
              f"(compute_type={self._compute_type})")

        self._model = WhisperModel(
            self._model_size,
            device="cpu",
            compute_type=self._compute_type,
        )
        print("[asr] Model loaded successfully")

    def record_audio(self) -> np.ndarray | None:
        """
        Record audio from microphone with silence-based endpointing.

        Returns a numpy array of audio samples (float32, mono, 16kHz),
        or None if no speech was detected.
        """
        import sounddevice as sd

        print("[asr] Listening... (speak now, silence to end)")

        chunk_duration = 0.1  # Process in 100ms chunks
        chunk_samples = int(self._sample_rate * chunk_duration)
        max_samples = int(self._sample_rate * self._max_utterance)

        audio_buffer = []
        silence_samples = 0
        silence_threshold_samples = int(self._silence_duration * self._sample_rate)
        has_speech = False
        total_samples = 0

        def compute_rms(audio_chunk: np.ndarray) -> float:
            return float(np.sqrt(np.mean(audio_chunk ** 2)))

        try:
            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="float32",
            ) as stream:
                while total_samples < max_samples:
                    chunk, overflowed = stream.read(chunk_samples)
                    chunk = chunk.flatten()
                    audio_buffer.append(chunk)
                    total_samples += len(chunk)

                    rms = compute_rms(chunk)

                    if rms > self._silence_threshold:
                        has_speech = True
                        silence_samples = 0
                    else:
                        silence_samples += len(chunk)

                    # End if we've had speech followed by enough silence
                    if has_speech and silence_samples >= silence_threshold_samples:
                        break

        except Exception as e:
            print(f"[asr] Recording error: {e}")
            return None

        if not has_speech:
            print("[asr] No speech detected")
            return None

        audio = np.concatenate(audio_buffer)

        # Trim trailing silence (keep a small tail)
        tail_samples = int(0.2 * self._sample_rate)
        if silence_samples > tail_samples:
            trim_amount = silence_samples - tail_samples
            audio = audio[:-trim_amount] if trim_amount < len(audio) else audio

        duration = len(audio) / self._sample_rate
        print(f"[asr] Recorded {duration:.1f}s of audio")

        return audio

    def transcribe_audio(self, audio: np.ndarray) -> dict:
        """
        Transcribe a numpy audio array.

        Returns a dict with:
            - text: transcribed text
            - language: detected language
            - latency_ms: transcription time in milliseconds
        """
        self._ensure_loaded()

        start_time = time.perf_counter()

        # faster-whisper expects a file path or numpy array
        # We'll save to a temporary WAV file for compatibility
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(self._channels)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self._sample_rate)
                # Convert float32 to int16
                audio_int16 = (audio * 32767).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())

        try:
            segments, info = self._model.transcribe(
                tmp_path,
                beam_size=self._beam_size,
                language=self._language,
                vad_filter=True,
            )

            # Collect all segment texts
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())

            text = " ".join(text_parts).strip()
        finally:
            # Clean up temp file
            try:
                Path(tmp_path).unlink()
            except OSError:
                pass

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "text": text,
            "language": info.language if info else self._language,
            "latency_ms": round(elapsed_ms, 1),
        }

    def listen_and_transcribe(self) -> dict:
        """
        Full pipeline: record from mic → transcribe → return result.

        Returns a dict with:
            - text: transcribed text (empty string if no speech)
            - language: detected language
            - latency_ms: transcription time (0 if no speech)
            - recording_duration_s: recording duration
        """
        audio = self.record_audio()

        if audio is None:
            return {
                "text": "",
                "language": self._language,
                "latency_ms": 0,
                "recording_duration_s": 0,
            }

        recording_duration = len(audio) / self._sample_rate
        result = self.transcribe_audio(audio)
        result["recording_duration_s"] = round(recording_duration, 2)

        return result

    def transcribe_file(self, filepath: str) -> dict:
        """Transcribe an audio file directly (for benchmarking)."""
        self._ensure_loaded()

        start_time = time.perf_counter()

        segments, info = self._model.transcribe(
            filepath,
            beam_size=self._beam_size,
            language=self._language,
            vad_filter=True,
        )

        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        text = " ".join(text_parts).strip()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "text": text,
            "language": info.language if info else self._language,
            "latency_ms": round(elapsed_ms, 1),
        }


def main():
    """Interactive ASR demo."""
    engine = ASREngine()

    print("\n[asr] Interactive ASR demo. Press Ctrl+C to exit.\n")
    try:
        while True:
            result = engine.listen_and_transcribe()
            if result["text"]:
                print(f"  Transcription: {result['text']}")
                print(f"  (latency={result['latency_ms']:.0f}ms, "
                      f"recording={result['recording_duration_s']:.1f}s)")
            print()
    except KeyboardInterrupt:
        print("\n[asr] Stopped.")


if __name__ == "__main__":
    main()
