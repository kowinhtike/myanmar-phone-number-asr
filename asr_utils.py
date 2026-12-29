# ==============================================================================
# asr_utils.py — Shared helpers for the Myanmar digit-ASR project
# (audio loading, log-mel + CMVN features, model loading, CTC decoding)
#
# Torch-free decoding / parsing / validation rules live in phone_rules.py and
# are re-exported here so existing callers (`U.tokens_to_digits`, ...) keep working.
# ==============================================================================
import json
import os
import subprocess
import sys
from pathlib import Path

# Must be set BEFORE torch is imported so unsupported MPS ops fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torchaudio

from phone_rules import (  # noqa: F401  (re-exported)
    BLANK_ID,
    DIGIT7_VARIANT_PROB,
    DIGIT7_VARIANT_WEIGHTS,
    DIGIT_SYLLABLE_VARIANTS,
    DIGIT_SYLLABLES,
    EXTRA_DIGIT_TOKENS,
    PHONE_RE,
    PLACE_SUFFIX_ZEROS,
    REPEAT_MARKERS,
    REPEAT_MAX_COUNT,
    REPEAT_MIN_COUNT,
    SAMPLE_RATE,
    allowed_ctc_token_ids,
    digit_token_ids,
    greedy_ctc_decode,
    sample_digit_syllables,
    tokens_to_digits,
    validate_phone,
)

ROOT = Path(__file__).resolve().parent
BASE_MODEL_DIR = ROOT / "base_model"


# ------------------------------------------------------------------------------
# Device
# ------------------------------------------------------------------------------
def pick_device(prefer: str = "auto") -> str:
    """Resolve the torch device: 'auto' -> mps > cuda > cpu."""
    if prefer != "auto":
        return prefer
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ------------------------------------------------------------------------------
# Audio I/O (ffmpeg pipe — no torchcodec dependency)
# ------------------------------------------------------------------------------
def load_audio_16k(path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 in [-1, 1] via ffmpeg."""
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {r.stderr.decode(errors='ignore')[:200]}")
    raw = r.stdout
    if len(raw) % 2:
        raw = raw[:-1]
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def pad_silence(wav: np.ndarray, seconds: float = 0.3, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pad silence at start and end so fast first/last digits are not clipped."""
    n = int(round(seconds * sr))
    if n <= 0:
        return wav
    z = np.zeros(n, dtype=wav.dtype)
    return np.concatenate([z, wav, z])


# ------------------------------------------------------------------------------
# Features: 80-dim log-mel + CMVN (computed on CPU, moved to device by caller)
# ------------------------------------------------------------------------------
class LogMelCMVN:
    """Matches freococo/myanmar_asr preprocessor_config.json + cmvn.json."""

    def __init__(self, cmvn_path=None):
        cmvn_path = Path(cmvn_path) if cmvn_path else BASE_MODEL_DIR / "cmvn.json"
        cmvn = json.loads(cmvn_path.read_text(encoding="utf-8"))
        self.mean = torch.tensor(cmvn["mean"], dtype=torch.float32)
        self.std = torch.tensor(cmvn["std"], dtype=torch.float32)
        if self.mean.numel() != 80 or self.std.numel() != 80:
            raise ValueError("cmvn.json must contain 80-dim mean/std")
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=80,
        )

    @torch.inference_mode()
    def __call__(self, wav: np.ndarray) -> torch.Tensor:
        """wav: 16 kHz mono float32 np.ndarray -> (1, T, 80) normalized features."""
        wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        mel = self.mel(wav_t.unsqueeze(0))                     # (1, 80, T)
        mel = torch.log(mel.clamp(min=1e-5))
        mel = (mel - self.mean.unsqueeze(-1)) / (self.std.unsqueeze(-1) + 1e-9)
        return mel.transpose(1, 2).contiguous()                # (1, T, 80)


# ------------------------------------------------------------------------------
# Model + vocab
# ------------------------------------------------------------------------------
def load_vocab(vocab_path=None):
    """Return (token2id, id2token) from vocab.json."""
    vocab_path = Path(vocab_path) if vocab_path else BASE_MODEL_DIR / "vocab.json"
    token2id = json.loads(vocab_path.read_text(encoding="utf-8"))
    id2token = {i: t for t, i in token2id.items()}
    return token2id, id2token


def load_asr_model(model_dir=None, device: str = "cpu", vocab_size=None):
    """Load the ConformerASR checkpoint (custom architecture from base_model/model.py)."""
    model_dir = Path(model_dir) if model_dir else BASE_MODEL_DIR
    if str(BASE_MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_MODEL_DIR))
    from model import load_model
    return load_model(
        weights_path=str(model_dir / "model.safetensors"),
        vocab_size=vocab_size,
        device=device,
    )
