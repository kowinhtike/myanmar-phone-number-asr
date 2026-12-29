# ==============================================================================
# asr_utils.py — Shared helpers for the Myanmar digit-ASR project
# (audio loading, log-mel + CMVN features, model loading, CTC decoding)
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

ROOT = Path(__file__).resolve().parent
BASE_MODEL_DIR = ROOT / "base_model"

SAMPLE_RATE = 16000
BLANK_ID = 0

# Exact Burmese syllable decomposition for digits 0-9 (verified against vocab.json)
DIGIT_SYLLABLES = {
    0: ["သု", "ည"],
    1: ["တစ်"],
    2: ["နှစ်"],
    3: ["သုံး"],
    4: ["လေး"],
    5: ["ငါး"],
    6: ["ခြောက်"],
    7: ["ခု", "နှစ်"],
    8: ["ရှစ်"],
    9: ["ကိုး"],
}

# Digit 7 is also commonly spoken as "ခွင်" (khwin) or "ခွန်" (khun) in Myanmar.
# Variants are matched by tokens_to_digits() and allowed during constrained CTC decoding.
DIGIT_SYLLABLE_VARIANTS = {
    7: [["ခွင်"], ["ခွန်"]],
}

# ~35% of spoken 7s use a variant; within variants, "ခွင်" dominates "ခွန်".
DIGIT7_VARIANT_PROB = 0.35          # total probability of using a variant for 7
DIGIT7_VARIANT_WEIGHTS = {"ခွင်": 0.70, "ခွန်": 0.30}

# Tokens that are digits on their own:
#   ခုနှစ် / ခွင် / ခွန် -> 7 (colloquial 7 forms)
#   ဝ   -> 0 (people often say "ဝ" for zero instead of "သုည")
#   နစ် -> 7 (formal "ခုနစ်" = ခု + နစ်; paired with ခု in tokens_to_digits)
# Only EXTRA_DIGIT_TOKENS are vocab.json tokens added to the constrained CTC set;
# "ခုနှစ်" is a merged text form that never appears as a single vocab token.
_MERGED_DIGIT_TOKENS = {"ခုနှစ်": 7, "ခွင်": 7, "ခွန်": 7, "ဝ": 0, "နစ်": 7}
EXTRA_DIGIT_TOKENS = {"ဝ": 0, "နစ်": 7}

# Spoken place-value suffixes used when people read phone digits in groups.
# The leading digit is already spoken, so the suffix only contributes trailing zeros:
#   "ကိုးငါးဆယ်"  -> ကိုး(9) ငါး(5) ဆယ် -> "950"
#   "နှစ်ရာ"      -> နှစ်(2) ရာ          -> "200"
#   "ကိုးထောင်"   -> ကိုး(9) ထောင်       -> "9000"
# These tokens are allowed during constrained CTC decoding and mapped by tokens_to_digits().
PLACE_SUFFIX_ZEROS = {"ဆယ်": "0", "ရာ": "00", "ထောင်": "000"}

# Repetition markers: "<digit> <count> <marker>" repeats the digit `count` times:
#   "ငါးနှစ်လုံး"  -> 55      "ကိုးသုံးလုံး" -> 999     "သုညသုံးလုံး" -> 000
#   "ခြောက်လေးလုံး" -> 6666   "သုံးငါးလုံး"  -> 33333   "ကိုးသုံးခါ"   -> 999
# The count digit and the repeated digit are both already in the decoded digit stream,
# so the marker collapses the last two digits into `base * count`.
REPEAT_MARKERS = {"လုံး", "ခါ"}
REPEAT_MIN_COUNT = 1
REPEAT_MAX_COUNT = 9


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


def digit_token_ids(token2id: dict) -> dict:
    """Map each digit 0-9 to ALL allowed vocab ids (canonical syllables + 7-variants)."""
    out, missing = {}, []
    for d, syls in DIGIT_SYLLABLES.items():
        ids = []
        for s in syls:
            if s not in token2id:
                missing.append(s)
            else:
                ids.append(token2id[s])
        for variant in DIGIT_SYLLABLE_VARIANTS.get(d, []):
            for s in variant:
                if s not in token2id:
                    missing.append(s)
                else:
                    ids.append(token2id[s])
        out[d] = ids
    if missing:
        raise KeyError(f"digit syllables missing from vocab.json: {missing}")
    return out


def allowed_ctc_token_ids(token2id: dict, blank_id: int = BLANK_ID) -> list:
    """Ids kept during constrained CTC decoding:
    <blank> + every digit syllable/variant + place suffixes (ဆယ်/ရာ/ထောင်)
    + repeat markers (လုံး/ခါ) + alternate digit tokens (ဝ, နစ်)."""
    ids = {blank_id}
    for d_ids in digit_token_ids(token2id).values():
        ids.update(d_ids)
    for group, label in ((PLACE_SUFFIX_ZEROS, "place-value"),
                         (REPEAT_MARKERS, "repeat-marker"),
                         (EXTRA_DIGIT_TOKENS, "digit-variant")):
        for t in group:
            if t not in token2id:
                raise KeyError(f"{label} token missing from vocab.json: {t}")
            ids.add(token2id[t])
    return sorted(ids)


def sample_digit_syllables(digit: int, rng=None) -> list:
    """Syllables for `digit`; 7 is randomly pronounced as a variant with DIGIT7_VARIANT_PROB."""
    import random as _random
    rng = rng or _random
    if digit == 7 and rng.random() < DIGIT7_VARIANT_PROB:
        names = list(DIGIT7_VARIANT_WEIGHTS)
        weights = [DIGIT7_VARIANT_WEIGHTS[n] for n in names]
        return [rng.choices(names, weights=weights, k=1)[0]]
    return list(DIGIT_SYLLABLES[digit])


def tokens_to_digits(tokens) -> tuple:
    """Map decoded syllable tokens -> (digit_string, unknown_tokens).

    'ခု နှစ်' (two tokens), 'ခုနှစ်' (merged text), 'ခွင်', 'ခွန်', 'ခု နစ်', 'ဝ' map to digits.
    Place-value suffixes (ဆယ်/ရာ/ထောင်) add trailing zeros after an already-spoken digit:
    'ကိုး ငါး ဆယ်' -> '950', 'နှစ် ရာ' -> '200'. A suffix with no preceding digit is unknown.
    Repetition markers (လုံး/ခါ) collapse the last two digits (base, count) into base*count:
    'ငါး နှစ် လုံး' -> '55', 'သု ည သုံး လုံး' -> '000', 'ကိုး သုံး ခါ' -> '999'.
    """
    single = {syls[0]: d for d, syls in DIGIT_SYLLABLES.items() if len(syls) == 1}
    out, unknown, i = [], [], 0
    while i < len(tokens):
        t = tokens[i]
        if t == "သု" and i + 1 < len(tokens) and tokens[i + 1] == "ည":
            out.append("0")
            i += 2
            continue
        if t == "ခု" and i + 1 < len(tokens) and tokens[i + 1] in ("နှစ်", "နစ်"):
            out.append("7")
            i += 2
            continue
        if t in _MERGED_DIGIT_TOKENS:
            out.append(str(_MERGED_DIGIT_TOKENS[t]))
            i += 1
            continue
        if t in single:
            out.append(str(single[t]))
            i += 1
            continue
        if t in PLACE_SUFFIX_ZEROS and out:
            out.append(PLACE_SUFFIX_ZEROS[t])
            i += 1
            continue
        if t in REPEAT_MARKERS and len(out) >= 2:
            count, base = int(out[-1]), out[-2]
            if REPEAT_MIN_COUNT <= count <= REPEAT_MAX_COUNT:
                del out[-2:]
                out.append(base * count)
                i += 1
                continue
        unknown.append(t)
        i += 1
    return "".join(out), unknown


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


def greedy_ctc_decode(ids, id2token: dict, blank_id: int = BLANK_ID) -> list:
    """CTC greedy decode: collapse consecutive repeats, drop blanks."""
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank_id:
            t = id2token.get(i)
            if t:
                out.append(t)
        prev = i
    return out
