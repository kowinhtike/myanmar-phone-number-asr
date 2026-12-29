#!/usr/bin/env python3
# ==============================================================================
# generate_tts_dataset.py — Phase 2
# Multi-engine synthetic Myanmar phone-number dataset generator.
#
# Engines (default weights):
#   40%  edge-tts  (Microsoft)     — my-MM-NilarNeural / my-MM-ThihaNeural, rate -10%..+35%
#   40%  nara-mini-v1 (local ONNX) — shoon / thazin / ko-banyar / htet-myat
#   20%  gTTS (Google, lang="my")
#   opt-in: howard-0.6b (local MLX, natural voice clone) — --howard-weight 0.2
#           weights: models/howard-0.6b/{mlx,assets/voice-reference.wav} (see howard_tts.py)
#
# Every clip: 11-digit phone "09xxxxxxxxx" -> syllable transcript (digit 7 randomly
# "ခု နှစ်" / "ခွင်" / "ခွန်" via asr_utils.sample_digit_syllables) -> TTS ->
# 16 kHz mono WAV with speed perturbation (0.85x–1.35x) + light background noise.
#
# Usage:
#   .venv/bin/python generate_tts_dataset.py --dry-run
#   .venv/bin/python generate_tts_dataset.py --num-clips 3000
#   .venv/bin/python generate_tts_dataset.py --verify
# ==============================================================================
import argparse
import asyncio
import csv
import hashlib
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import asr_utils as U

SAMPLE_RATE = 16000
EDGE_VOICES = ["my-MM-NilarNeural", "my-MM-ThihaNeural"]
NARA_VOICES = ["shoon", "thazin", "ko-banyar", "htet-myat"]
NARA_REPO = "YeeNyunn/nara-mini-v1"
NARA_DIR = ROOT / "models" / "nara-mini-v1"
HOWARD_DIR = ROOT / "models" / "howard-0.6b" / "mlx"
HOWARD_REF_WAV = ROOT / "models" / "howard-0.6b" / "assets" / "voice-reference.wav"

META_FIELDS = ["id", "wav", "phone", "syllables", "engine", "voice", "tts_rate", "speed", "snr_db", "duration_s"]

NARA_FRONTEND_FILES = [
    "frontend/__init__.py", "frontend/char_map.py", "frontend/english.py",
    "frontend/g2p_my.py", "frontend/lexicon_exceptions.tsv", "frontend/mined_rules.tsv",
    "frontend/my_numbers.py", "frontend/nara_frontend.py", "frontend/nara_names.py",
]


# ==============================================================================
# Plan (deterministic per clip: seeded by seed + clip index)
# ==============================================================================
def _stable_seed(key: str) -> int:
    """Deterministic 64-bit integer seed from a string key."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def _digit_syllables(d, rng, args):
    """Syllables for one digit, honouring optional zero ("ဝ") / formal-7 ("ခု နစ်") styles.

    When the optional probs are 0 the rng sequence is identical to the original
    sample_digit_syllables() call, so existing plans stay byte-for-byte reproducible.
    """
    if d == 0 and args.zero_as_wa_prob > 0 and rng.random() < args.zero_as_wa_prob:
        return ["ဝ"]
    if d == 7 and args.formal7_prob > 0 and rng.random() < args.formal7_prob:
        return ["ခု", "နစ်"]
    return U.sample_digit_syllables(d, rng)


def _inject_repeat_run(digits, prefix_len, rng):
    """Pick (or inject) a run of 2-5 equal digits after the prefix.

    Returns (phone, (start, length, digit)). Reuses an existing run when the random
    phone already has one, otherwise replaces a random slice with one repeated digit.
    """
    runs = []
    i = 0
    while i < len(digits):
        j = i
        while j + 1 < len(digits) and digits[j + 1] == digits[i]:
            j += 1
        if j - i + 1 >= 2 and i >= prefix_len:
            runs.append((i, j - i + 1, digits[i]))
        i = j + 1
    if runs:
        start, length, d = rng.choice(runs)
        return digits, (start, min(length, 5), d)
    length = rng.choices([2, 3, 4, 5], weights=[0.45, 0.30, 0.15, 0.10], k=1)[0]
    start = rng.randrange(prefix_len, len(digits) - length + 1)
    d = rng.randrange(10)
    phone = digits[:start] + str(d) * length + digits[start + length:]
    return phone, (start, length, d)


def make_plan(args, nara_voices):
    plan = []
    for i in range(args.num_clips):
        rng = random.Random(f"{args.seed}:{i}")
        digits = args.prefix + "".join(str(rng.randrange(10)) for _ in range(args.num_digits - len(args.prefix)))
        rep_run = None
        if args.repeat_prob > 0 and rng.random() < args.repeat_prob:
            digits, rep_run = _inject_repeat_run(digits, len(args.prefix), rng)
        syllables = []
        if rep_run is None:
            for d in digits:
                syllables += _digit_syllables(int(d), rng, args)
        else:
            start, length, _ = rep_run
            for idx, ch in enumerate(digits):
                if idx == start:
                    syllables += _digit_syllables(int(ch), rng, args)
                    syllables += U.DIGIT_SYLLABLES[length]          # count 2..5
                    if args.repeat_marker_prob > 0 and rng.random() < args.repeat_marker_prob:
                        syllables.append("ခါ")
                    else:
                        syllables.append("လုံး")
                elif start < idx < start + length:
                    continue
                else:
                    syllables += _digit_syllables(int(ch), rng, args)
        engine = rng.choices(["edge", "nara", "gtts", "howard"],
                             weights=[args.edge_weight, args.nara_weight, args.gtts_weight,
                                      args.howard_weight], k=1)[0]
        if engine == "edge":
            voice = rng.choice(args.edge_voices)
            tts_rate = rng.randrange(args.edge_rate_min, args.edge_rate_max + 1, 5)
        elif engine == "nara":
            voice = rng.choice(nara_voices)
            tts_rate = None
        elif engine == "howard":
            voice = args.howard_voice
            tts_rate = None
        else:
            voice = args.gtts_lang
            tts_rate = None
        plan.append({
            "id": f"{args.id_prefix}{i:05d}",
            "phone": digits,
            "syllables": " ".join(syllables),
            "engine": engine,
            "voice": voice,
            "tts_rate": tts_rate,
            "speed": round(rng.uniform(args.speed_min, args.speed_max), 3),
            "snr_db": round(rng.uniform(args.snr_min, args.snr_max), 1),
        })
    return plan


# ==============================================================================
# Engine 1: Microsoft edge-tts
# ==============================================================================
def synth_edge(text, voice, rate, out_path):
    import edge_tts

    async def _run():
        comm = edge_tts.Communicate(text, voice, rate=f"{rate:+d}%")
        await comm.save(str(out_path))

    asyncio.run(_run())
    if not out_path.exists() or out_path.stat().st_size < 1000:
        raise RuntimeError("edge-tts produced an empty file")


# ==============================================================================
# Engine 2: gTTS (Google Translate TTS)
# ==============================================================================
def synth_gtts(text, lang, out_path):
    from gtts import gTTS
    gTTS(text=text, lang=lang, slow=False).save(str(out_path))
    if not out_path.exists() or out_path.stat().st_size < 1000:
        raise RuntimeError("gTTS produced an empty file")


# ==============================================================================
# Engine 3: nara-mini-v1 (local ONNX, Kokoro-based, Apache-2.0)
# Core logic mirrors YeeNyunn/nara-mini-v1 synthesize.py, with cached sessions.
# ==============================================================================
def _split_speech(text, limit=200):
    import re
    units = []
    for sentence in re.split(r'(?<=[။!?…\n])\s*', text):
        for clause in re.split(r'(?<=၊)\s*', sentence):
            while len(clause) > limit:
                cut = clause.rfind(' ', 0, limit)
                if cut <= 0:
                    cut = limit
                units.append(clause[:cut])
                clause = clause[cut:].strip()
            if clause.strip():
                units.append(clause.strip())
    pieces, current = [], ''
    for unit in units:
        if current and len(current) + 1 + len(unit) > limit:
            pieces.append(current)
            current = unit
        else:
            current = f'{current} {unit}'.strip()
    if current:
        pieces.append(current)
    return pieces


class NaraEngine:
    """Cached ONNX sessions for nara-mini-v1 voices (24 kHz mono output)."""

    def __init__(self, nara_dir=NARA_DIR, threads=4):
        self.dir = Path(nara_dir)
        if str(self.dir) not in sys.path:
            sys.path.insert(0, str(self.dir))
        self.threads = threads
        self._lock = threading.Lock()
        self._sessions = {}
        self._meta = {}
        self._frontend = None

    def _load(self, voice):
        with self._lock:
            if voice in self._sessions:
                return
            if self._frontend is None:
                from frontend.english import to_tokens
                from frontend.my_numbers import verbalize
                from frontend.nara_frontend import phonemize, prepare_names
                self._frontend = (to_tokens, verbalize, phonemize, prepare_names)
            import onnxruntime as ort
            vdir = self.dir / "onnx" / voice
            for f in ("encoder.onnx", "decoder.onnx", "voice.json"):
                if not (vdir / f).exists():
                    raise FileNotFoundError(f"nara voice '{voice}' missing {vdir / f} (run without --no-download)")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            enc = ort.InferenceSession(str(vdir / "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
            dec = ort.InferenceSession(str(vdir / "decoder.onnx"), opts, providers=["CPUExecutionProvider"])
            self._meta[voice] = json.loads((vdir / "voice.json").read_text(encoding="utf-8"))
            self._sessions[voice] = (enc, dec)

    def synth(self, voice, text):
        self._load(voice)
        to_tokens, verbalize, phonemize, prepare_names = self._frontend
        meta = self._meta[voice]
        enc, dec = self._sessions[voice]
        audio = []
        for piece in _split_speech(verbalize(text)):
            chars = phonemize(to_tokens(prepare_names(piece)))
            tokens = [meta["vocab"][c] for c in chars if c in meta["vocab"]]
            if not tokens:
                raise ValueError("nara: passage produced no phonemes")
            if len(tokens) > 508:
                raise ValueError("nara: passage exceeds phoneme context limit")
            idx = int(np.argmin(np.abs(np.asarray(meta["centers"]) - len(tokens))))
            style = np.asarray([meta["styles"][idx]], dtype=np.float32)
            durations, prosody, encoded_text = enc.run(
                ["durations", "prosody", "text"],
                {"tokens": np.asarray([[0, *tokens, 0]], dtype=np.int64), "style": style})
            if durations.min() < 1 or not 1 <= durations.sum() <= 20000:
                raise ValueError("nara: invalid predicted duration")
            samples = dec.run(None, {
                "prosody": np.repeat(prosody, durations[0], axis=2),
                "text": np.repeat(encoded_text, durations[0], axis=2),
                "style": style,
            })[0].reshape(-1)
            if samples.size < 2400 or not np.isfinite(samples).all():
                raise ValueError("nara: model produced invalid audio")
            if audio:
                audio.append(np.zeros(4800, dtype=np.float32))
            audio.append(samples.astype(np.float32))
        return np.clip(np.concatenate(audio), -1, 1)


def _download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "myanmar-asr-digits/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def ensure_nara_model(nara_dir, voices):
    """Download nara-mini-v1 frontend + requested voice files if missing."""
    nara_dir = Path(nara_dir)
    base = f"https://huggingface.co/{NARA_REPO}/resolve/main"
    needed = ["LICENSE", "NOTICE"] + NARA_FRONTEND_FILES
    for v in voices:
        needed += [f"onnx/{v}/encoder.onnx", f"onnx/{v}/decoder.onnx", f"onnx/{v}/voice.json"]
    missing = [rel for rel in needed
               if not (nara_dir / rel).exists()
               or ((nara_dir / rel).stat().st_size == 0 and not rel.endswith("__init__.py"))]
    for rel in missing:
        dest = nara_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading nara-mini-v1/{rel} ...", flush=True)
        _download(f"{base}/{rel}", dest)


# ==============================================================================
# Post-processing: resample 16k mono + speed perturbation + light noise
# ==============================================================================
def decode_with_speed(src_path, speed, sr=SAMPLE_RATE):
    """Decode any audio -> 16 kHz mono float32, applying tempo change (pitch preserved)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src_path)]
    if abs(speed - 1.0) > 1e-3:
        cmd += ["-af", f"atempo={speed:.4f}"]
    cmd += ["-ar", str(sr), "-ac", "1", "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def add_noise_and_gain(x, snr_db, rng):
    """Add light Gaussian background noise at the given SNR (dB) + random gain.

    rng: numpy Generator (np.random.default_rng).
    """
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    y = x + rng.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
    y = y * rng.uniform(0.6, 1.0)
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def process_clip(spec, args, nara_engine, semaphores, wav_dir, tmp_root, howard_engine=None):
    out_wav = wav_dir / f"{spec['id']}.wav"
    last_err = None
    for attempt in range(1, args.max_retries + 1):
        # Per-thread scratch file, overwritten in place (no per-clip temp dirs / deletes)
        ext = ".wav" if spec["engine"] in ("nara", "howard") else ".mp3"
        src = tmp_root / f"worker_{threading.get_ident()}{ext}"
        try:
            if spec["engine"] == "edge":
                with semaphores["edge"]:
                    synth_edge(spec["syllables"], spec["voice"], spec["tts_rate"], src)
            elif spec["engine"] == "gtts":
                with semaphores["gtts"]:
                    synth_gtts(spec["syllables"], spec["voice"], src)
            elif spec["engine"] == "howard":
                with semaphores["howard"]:
                    samples, sr = howard_engine.synthesize(spec["syllables"])
                sf.write(str(src), samples, sr, subtype="FLOAT")
            else:
                with semaphores["nara"]:
                    samples = nara_engine.synth(spec["voice"], spec["syllables"])
                sf.write(str(src), samples, 24000, subtype="FLOAT")

            audio = decode_with_speed(src, spec["speed"])
            dur = len(audio) / SAMPLE_RATE
            if dur < args.min_dur:
                raise RuntimeError(f"too short: {dur:.2f}s")
            if dur > args.max_dur:
                raise RuntimeError(f"too long: {dur:.2f}s")
            rng = np.random.default_rng(_stable_seed(f"{args.seed}:{spec['id']}:post"))
            audio = add_noise_and_gain(audio, spec["snr_db"], rng)
            sf.write(str(out_wav), audio, SAMPLE_RATE, subtype="PCM_16")
            return {**spec, "wav": str(out_wav.relative_to(ROOT)), "duration_s": round(dur, 3)}
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < args.max_retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"{spec['id']} failed after {args.max_retries} tries: {last_err}")


# ==============================================================================
# Metadata helpers
# ==============================================================================
def read_metadata(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finalize_metadata(path, fields):
    """Deduplicate by id, sort by id, rewrite atomically."""
    rows = read_metadata(path)
    if not rows:
        return
    by_id = {r["id"]: r for r in rows}
    ordered = [by_id[k] for k in sorted(by_id)]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(ordered)
    tmp.replace(path)


# ==============================================================================
# Stats / verify
# ==============================================================================
def _count_7_variants(rows):
    c = {"ခု နှစ်": 0, "ခွင်": 0, "ခွန်": 0}
    for r in rows:
        toks = r["syllables"].split()
        for i, t in enumerate(toks):
            if t == "ခွင်":
                c["ခွင်"] += 1
            elif t == "ခွန်":
                c["ခွန်"] += 1
            elif t == "ခု" and i + 1 < len(toks) and toks[i + 1] == "နှစ်":
                c["ခု နှစ်"] += 1
    return c


def print_stats(rows, label):
    n = len(rows)
    print(f"\n{label}: {n} clips")
    if not n:
        return
    def dist(key):
        d = {}
        for r in rows:
            d[r[key]] = d.get(r[key], 0) + 1
        return {k: f"{v} ({v / n * 100:.1f}%)" for k, v in sorted(d.items(), key=lambda kv: -kv[1])}
    print("  engines:", dist("engine"))
    print("  voices :", dist("voice"))
    v7 = _count_7_variants(rows)
    tot7 = sum(v7.values())
    if tot7:
        print("  digit-7 pronunciation:", {k: f"{v} ({v / tot7 * 100:.1f}%)" for k, v in v7.items()})
    durs = [float(r["duration_s"]) for r in rows if r.get("duration_s")]
    if durs:
        print(f"  duration: mean {np.mean(durs):.2f}s  min {min(durs):.2f}s  max {max(durs):.2f}s")


def verify_dataset(args, meta_path, wav_dir):
    rows = read_metadata(meta_path)
    if not rows:
        print(f"No metadata at {meta_path}")
        return False
    bad = []
    for r in rows:
        p = ROOT / r["wav"]
        if not p.exists():
            bad.append((r["id"], "missing wav"))
            continue
        try:
            info = sf.info(str(p))
            if info.samplerate != SAMPLE_RATE:
                bad.append((r["id"], f"sr={info.samplerate}"))
            if info.channels != 1:
                bad.append((r["id"], f"channels={info.channels}"))
            if info.subtype != "PCM_16":
                bad.append((r["id"], f"subtype={info.subtype}"))
            if abs(info.duration - float(r["duration_s"])) > 0.05:
                bad.append((r["id"], f"dur mismatch {info.duration:.2f} vs {r['duration_s']}"))
        except Exception as e:  # noqa: BLE001
            bad.append((r["id"], f"unreadable: {e}"))
    print_stats(rows, "Dataset")
    print(f"\n  verified {len(rows)} rows, problems: {len(bad)}")
    for b in bad[:20]:
        print("   -", b)
    ok = not bad
    print("  RESULT:", "PASS" if ok else "FAIL")
    return ok


# ==============================================================================
# Main
# ==============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Phase 2 — multi-engine TTS dataset generator")
    ap.add_argument("--num-clips", type=int, default=3000)
    ap.add_argument("--id-prefix", default="tts_", help="clip id prefix (use e.g. howard_ to append a new batch)")
    ap.add_argument("--out-dir", default="data/tts_wavs")
    ap.add_argument("--metadata", default="data/tts_metadata.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--num-digits", type=int, default=11)
    ap.add_argument("--prefix", default="09")
    # engine mix
    ap.add_argument("--edge-weight", type=float, default=0.4)
    ap.add_argument("--nara-weight", type=float, default=0.4)
    ap.add_argument("--gtts-weight", type=float, default=0.2)
    ap.add_argument("--howard-weight", type=float, default=0.0)
    ap.add_argument("--edge-voices", default=",".join(EDGE_VOICES))
    ap.add_argument("--edge-rate-min", type=int, default=-10)
    ap.add_argument("--edge-rate-max", type=int, default=35)
    ap.add_argument("--nara-voices", default=",".join(NARA_VOICES))
    ap.add_argument("--nara-dir", default=str(NARA_DIR))
    ap.add_argument("--nara-threads", type=int, default=4)
    ap.add_argument("--howard-voice", default="reference")
    ap.add_argument("--howard-model", default=str(HOWARD_DIR))
    ap.add_argument("--howard-ref-wav", default=str(HOWARD_REF_WAV))
    ap.add_argument("--gtts-lang", default="my")
    # spoken-style options (all default 0 -> original plan unchanged)
    ap.add_argument("--repeat-prob", type=float, default=0.0,
                    help="prob. a clip uses '<digit> <count> လုံး/ခါ' repetition form")
    ap.add_argument("--repeat-marker-prob", type=float, default=0.0,
                    help="among repeat clips, prob. the marker is 'ခါ' instead of 'လုံး'")
    ap.add_argument("--zero-as-wa-prob", type=float, default=0.0,
                    help="prob. a 0 is spoken as 'ဝ' instead of 'သုည'")
    ap.add_argument("--formal7-prob", type=float, default=0.0,
                    help="prob. a 7 is spoken as 'ခု နစ်' (formal) instead of 'ခု နှစ်'/'ခွင်'/'ခွန်'")
    # post-processing
    ap.add_argument("--speed-min", type=float, default=0.85)
    ap.add_argument("--speed-max", type=float, default=1.35)
    ap.add_argument("--snr-min", type=float, default=20.0)
    ap.add_argument("--snr-max", type=float, default=35.0)
    ap.add_argument("--min-dur", type=float, default=0.8)
    ap.add_argument("--max-dur", type=float, default=30.0)
    # robustness
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--edge-concurrency", type=int, default=4)
    ap.add_argument("--gtts-concurrency", type=int, default=2)
    ap.add_argument("--nara-concurrency", type=int, default=1)
    ap.add_argument("--howard-concurrency", type=int, default=1)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    meta_path = ROOT / args.metadata
    wav_dir = ROOT / args.out_dir
    edge_voices = [v.strip() for v in args.edge_voices.split(",") if v.strip()]
    nara_voices = [v.strip() for v in args.nara_voices.split(",") if v.strip()]
    args.edge_voices = edge_voices
    args.gtts_lang = args.gtts_lang

    if args.verify:
        ok = verify_dataset(args, meta_path, wav_dir)
        sys.exit(0 if ok else 1)

    wsum = args.edge_weight + args.nara_weight + args.gtts_weight + args.howard_weight
    if wsum <= 0:
        sys.exit("engine weights must sum to > 0")

    print("=" * 70)
    print("Phase 2 — generate_tts_dataset.py (multi-engine)")
    print("=" * 70)

    plan = make_plan(args, nara_voices)
    done = set()
    if meta_path.exists() and not args.overwrite:
        done = {r["id"] for r in read_metadata(meta_path) if (ROOT / r["wav"]).exists()}
    todo = [s for s in plan if s["id"] not in done]
    print(f"plan: {len(plan)} clips | already done: {len(done)} | to generate: {len(todo)}")
    print_stats(todo, "Planned (remaining)")
    if args.dry_run:
        print("\n(dry run — nothing generated)")
        return

    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = ROOT / ".cache" / "tts_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    nara_engine = None
    if any(s["engine"] == "nara" for s in todo):
        if not args.no_download:
            ensure_nara_model(args.nara_dir, nara_voices)
        nara_engine = NaraEngine(args.nara_dir, threads=args.nara_threads)

    howard_engine = None
    if any(s["engine"] == "howard" for s in todo):
        from howard_tts import HowardTTS
        howard_engine = HowardTTS(args.howard_model, args.howard_ref_wav)
        howard_engine.load()
        print(f"howard-0.6b loaded: {args.howard_model}", flush=True)

    semaphores = {
        "edge": threading.Semaphore(args.edge_concurrency),
        "gtts": threading.Semaphore(args.gtts_concurrency),
        "nara": threading.Semaphore(args.nara_concurrency),
        "howard": threading.Semaphore(args.howard_concurrency),
    }

    write_header = not meta_path.exists() or meta_path.stat().st_size == 0
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    t_start = time.time()
    with open(meta_path, "a", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=META_FIELDS)
        if write_header:
            writer.writeheader()
            mf.flush()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_clip, spec, args, nara_engine, semaphores, wav_dir, tmp_root,
                                   howard_engine): spec
                       for spec in todo}
            for fut in as_completed(futures):
                spec = futures[fut]
                try:
                    row = fut.result()
                    writer.writerow({k: row.get(k, "") for k in META_FIELDS})
                    mf.flush()
                    ok += 1
                    if ok % 25 == 0 or ok == len(todo):
                        el = time.time() - t_start
                        rate = ok / el if el > 0 else 0
                        eta = (len(todo) - ok) / rate if rate > 0 else 0
                        print(f"  [{ok}/{len(todo)}] ok={ok} failed={len(failed)} "
                              f"({rate:.2f} clips/s, eta {eta / 60:.1f} min)", flush=True)
                except Exception as e:  # noqa: BLE001
                    failed.append((spec["id"], str(e)))
                    print(f"  [FAIL] {spec['id']}: {e}", flush=True)

    finalize_metadata(meta_path, META_FIELDS)
    for f in tmp_root.glob("worker_*"):
        try:
            f.unlink()
        except OSError:
            pass
    elapsed = time.time() - t_start
    print(f"\ndone in {elapsed / 60:.1f} min | ok={ok} failed={len(failed)}")
    for fid, err in failed[:10]:
        print("  -", fid, err)
    rows = read_metadata(meta_path)
    print_stats(rows, "Dataset (all)")
    print(f"metadata -> {meta_path.relative_to(ROOT)}")
    if failed:
        print("\nRe-run the same command to retry failed clips (resume skips finished ones).")


if __name__ == "__main__":
    main()
