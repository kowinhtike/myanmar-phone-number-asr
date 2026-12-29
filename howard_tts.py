#!/usr/bin/env python3
# ==============================================================================
# howard_tts.py — Local Howard-0.6B Burmese TTS engine (MLX, Apple Silicon)
#
# Adapted from myanmar-live-translator (src/myanmar_live_translator/tts.py):
#   - keeps only the synthesis path (no speaker playback / queue / metrics)
#   - returns float32 mono audio + sample rate, can write 16 kHz wav directly
#
# Weights : models/howard-0.6b/mlx      (aungzaythant/Howard-0.6B, Apache-2.0)
# Ref wav : models/howard-0.6b/assets/voice-reference.wav
# Override with env HOWARD_MODEL / HOWARD_REF_WAV.
#
# Usage:
#   .venv/bin/python howard_tts.py "မင်္ဂလာပါ" --out out.wav
#   .venv/bin/python howard_tts.py "မင်္ဂလာပါ" --out out.wav --sr 16000 --speed 1.1
# ==============================================================================
import argparse
import os
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "models" / "howard-0.6b" / "mlx"
DEFAULT_REF_WAV = ROOT / "models" / "howard-0.6b" / "assets" / "voice-reference.wav"
SAMPLE_RATE = 24_000
REF_TEXT = (
    "မြန်မာဘာသာစကားအတွက် AI အသံပလက်ဖောင်းဖြစ်ပါတယ်။ "
    "စိတ်ချစွာအသုံးပြုနိုင်ပါတယ်။"
)


class TTSError(RuntimeError):
    """Raised when Howard TTS cannot be loaded or used."""


def model_dir() -> Path:
    return Path(os.environ.get("HOWARD_MODEL", str(DEFAULT_MODEL_DIR)))


def ref_wav() -> Path:
    return Path(os.environ.get("HOWARD_REF_WAV", str(DEFAULT_REF_WAV)))


def _trim(samples: np.ndarray, rate: int) -> np.ndarray:
    """Keep sustained speech, drop low-level leading/trailing blips, add 8 ms fades."""
    if samples.size == 0:
        return samples
    window = max(1, int(0.04 * rate))
    if samples.size <= window * 2:
        return samples
    values = samples.astype(np.float64)
    squares = np.concatenate(([0.0], np.cumsum(values * values)))
    rms = np.sqrt((squares[window:] - squares[:-window]) / window)
    threshold = max(0.01, float(np.max(rms)) * 0.06)
    active = np.flatnonzero(rms > threshold)
    if active.size == 0:
        return samples
    first = max(0, int(active[0]) - int(0.02 * rate))
    last = min(samples.size, int(active[-1]) + window + int(0.03 * rate))
    trimmed = samples[first:last].astype(np.float32)
    fade = max(1, int(0.008 * rate))
    if trimmed.size > fade * 2:
        trimmed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return trimmed


def resample_float(x: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Polyphase resample of float32 mono audio."""
    if from_rate == to_rate or x.size == 0:
        return x.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    g = gcd(int(from_rate), int(to_rate))
    out = resample_poly(x.astype(np.float32), int(to_rate) // g, int(from_rate) // g)
    return out.astype(np.float32)


class HowardTTS:
    """Howard-0.6B Burmese TTS (zero-shot voice clone from a reference wav)."""

    def __init__(self, model_path=None, ref_wav_path=None, ref_text=REF_TEXT, speed=1.0):
        self.model_dir = Path(model_path) if model_path else model_dir()
        self.ref_wav = Path(ref_wav_path) if ref_wav_path else ref_wav()
        self.ref_text = ref_text
        self.speed = float(speed)
        self._model = None

    def load(self):
        if self._model is None:
            if not self.model_dir.is_dir():
                raise TTSError(f"Howard weights not found: {self.model_dir}")
            if not self.ref_wav.exists():
                raise TTSError(f"Reference voice not found: {self.ref_wav}")
            try:
                from mlx_audio.tts.utils import load_model
            except ImportError as e:
                raise TTSError("mlx-audio is not installed (uv pip install mlx-audio)") from e
            self._model = load_model(str(self.model_dir))
        return self._model

    def synthesize(self, text: str, speed=None) -> tuple:
        """Return (float32 mono samples in [-1, 1], sample_rate)."""
        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32), SAMPLE_RATE
        model = self.load()
        results = list(
            model.generate(
                text=text,
                ref_audio=str(self.ref_wav),
                ref_text=self.ref_text,
            )
        )
        if not results:
            raise TTSError("Howard produced no audio")
        audio = results[0].audio
        values = np.asarray(
            audio.tolist() if hasattr(audio, "tolist") else audio, dtype=np.float32
        )
        rate = int(getattr(results[0], "sample_rate", SAMPLE_RATE))
        sp = self.speed if speed is None else float(speed)
        if sp != 1.0 and values.size:
            # Speed up (or slow down) by resampling; keeps pitch unchanged in time only.
            target = max(1, int(round(values.size / sp)))
            indices = np.linspace(0, values.size - 1, target)
            values = np.interp(indices, np.arange(values.size), values).astype(np.float32)
        values = _trim(np.clip(values, -1.0, 1.0), rate)
        return values, rate

    def synthesize_to_wav(self, path, text: str, sr: int = 16000, speed=None) -> dict:
        """Synthesize `text` and write a mono PCM_16 wav at `sr` (default 16 kHz)."""
        import soundfile as sf

        values, rate = self.synthesize(text, speed=speed)
        if sr and sr != rate:
            values = resample_float(values, rate, sr)
            rate = sr
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), values, rate, subtype="PCM_16")
        return {"path": str(path), "sr": rate, "duration_s": round(len(values) / rate, 3)}


def main():
    ap = argparse.ArgumentParser(description="Howard-0.6B Burmese TTS (local MLX)")
    ap.add_argument("text", help="Burmese text to synthesize")
    ap.add_argument("--out", default="howard_out.wav")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--ref-wav", default=None)
    args = ap.parse_args()

    tts = HowardTTS(args.model_dir, args.ref_wav, speed=args.speed)
    info = tts.synthesize_to_wav(args.out, args.text, sr=args.sr, speed=args.speed)
    print(info)


if __name__ == "__main__":
    main()
