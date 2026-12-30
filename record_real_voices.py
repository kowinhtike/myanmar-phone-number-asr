#!/usr/bin/env python3
# ==============================================================================
# record_real_voices.py — real-voice dataset recorder (Phase 3 / v4)
#
# Local web recorder for collecting REAL human recordings of Myanmar phone
# numbers (09xxxxxxxxx). Open http://127.0.0.1:8766/ — it shows ONE prompt at a
# time (phone digits + spoken syllable guide + speaking mode), records from the
# mic with MediaRecorder, converts to 16 kHz mono WAV with ffmpeg, saves to
# data/real_wavs/<speaker>_<idx>.wav and updates data/real_metadata.csv.
#
# The prompt plan is deterministic per (speaker, seed, index) so recording can
# be paused / resumed any time. The last --test-count prompts of each speaker
# are marked split=test (never used for training -> honest real-voice accuracy).
#
# Usage:
#   .venv/bin/python record_real_voices.py --speaker winhtike --count 120 --test-count 20
#   .venv/bin/python record_real_voices.py --list      # print the prompt plan
#   .venv/bin/python record_real_voices.py --verify    # check files + metadata
# ==============================================================================
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import uuid
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from phone_rules import (  # noqa: E402  (torch-free)
    DIGIT7_VARIANT_WEIGHTS,
    DIGIT_SYLLABLES,
    PLACE_SUFFIX_ZEROS,
    SAMPLE_RATE,
    sample_digit_syllables,
    tokens_to_digits,
)

WEB_DIR = ROOT / "web"
TMP_DIR = ROOT / ".cache" / "rec_upload"
DEFAULT_OUT_DIR = ROOT / "data" / "real_wavs"
DEFAULT_META = ROOT / "data" / "real_metadata.csv"

META_FIELDS = ["id", "wav", "phone", "syllables", "speaker", "split", "pattern",
               "duration_s", "rms_dbfs", "created_at"]

PATTERNS = ["normal", "slow", "fast", "repeat", "grouped3", "grouped4"]
PATTERN_WEIGHTS = [0.30, 0.08, 0.08, 0.14, 0.20, 0.20]
PATTERN_MY = {"normal": "ပုံမှန်", "slow": "တိုးတိုး", "fast": "မြန်မြန်",
              "repeat": "ထပ်ဂဏန်း (လုံး/ခါ)",
              "grouped3": "အုပ်စုခွဲ (၃ လုံးတစ်ဖျက်)",
              "grouped4": "အုပ်စုခွဲ (၄ လုံးတစ်ဖြတ်)",
              "place": "အခေါ်အဝေါ် (ဆယ်/ရာ/ထောင်)"}

# Batch 2 (indices >= PLACE_BATCH_START): place-value readings such as
# "ကိုးဆယ်" (90), "ရှစ်ရာ" (800), "ကိုးထောင်" (9000). The TTS dataset has no
# place-value clips at all, so v4 needs real-voice examples of these forms.
PLACE_BATCH_START = 120
PLACE_SUFFIX_WEIGHTS = {"ဆယ်": 0.40, "ရာ": 0.35, "ထောင်": 0.25}
PLACE_CHUNK_COUNT_WEIGHTS = {1: 0.55, 2: 0.35, 3: 0.10}


def group_phone(phone: str, pattern: str):
    """Suggested chunking for grouped readings (display only; digits unchanged).
    grouped3: 09 807 256 605 (2+3+3+3)   grouped4: 0980 7256 605 (4+4+3)"""
    if pattern == "grouped3" and len(phone) == 11:
        return f"{phone[:2]} {phone[2:5]} {phone[5:8]} {phone[8:]}"
    if pattern == "grouped4" and len(phone) == 11:
        return f"{phone[:4]} {phone[4:8]} {phone[8:]}"
    return None

ZERO_STYLE_WA_PROB = 0.0      # 0 = always သုည (user preference 12:19: never ask for ဝ in real-voice prompts;
                              # v4 still sees "ဝ" from the TTS training data)
FORMAL7_PROB = 0.04           # "ခု နစ်" instead of "ခု နှစ်"
REPEAT_MARKER_PROB = 0.30     # "ခါ" instead of "လုံး"

MAX_REC_S = 20.0
MIN_REC_S = 0.8
MIN_RMS_DBFS = -50.0          # reject clips that are basically silence
MAX_CLIP_FRAC = 0.15          # reject clips with >15% clipped samples
MAX_BODY = 25 * 1024 * 1024   # 25 MB

EXT_BY_CT = {
    "audio/webm": ".webm", "audio/ogg": ".ogg", "audio/opus": ".opus",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/mpeg": ".mp3", "audio/flac": ".flac",
}


# ==============================================================================
# Prompt plan (deterministic per speaker + seed + index)
# ==============================================================================
def _digit_syllables(d: int, rng, zero_style: str = "syllable") -> list:
    """Syllables for one digit.

    Zero style is chosen ONCE per phone number ("syllable" = သုည everywhere,
    "wa" = ဝ everywhere) so a prompt never mixes သုည သုည ဝ inside one number.
    Digit-7 variants (ခွင် / ခွန် / ခု နှစ်) may still vary within a number,
    which is how people actually read phone numbers.
    """
    if d == 0 and zero_style == "wa":
        return ["ဝ"]
    if d == 7 and rng.random() < FORMAL7_PROB:
        return ["ခု", "နစ်"]
    return sample_digit_syllables(d, rng)


def _inject_repeat_run(digits: str, prefix_len: int, rng):
    """Pick (or inject) a run of 2-5 equal digits after the prefix -> (phone, (start, length, digit))."""
    runs, i = [], 0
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


def _force_7_variant(rng) -> list:
    """7 spoken as ခွင် / ခွန် (used when the next digit is 2 = နှစ်, so the guide
    never reads 'ခုနှစ် နှစ်' which looks like a duplicated word)."""
    names = list(DIGIT7_VARIANT_WEIGHTS)
    weights = [DIGIT7_VARIANT_WEIGHTS[n] for n in names]
    return [rng.choices(names, weights=weights, k=1)[0]]


def _digit_for_guide(d: int, next_d, rng, zero_style: str) -> list:
    """Syllables for one digit; 7 before 2 uses a variant to avoid 'ခုနှစ် နှစ်'."""
    if d == 7 and next_d == 2:
        return _force_7_variant(rng)
    return _digit_syllables(d, rng, zero_style)


def _syllables_for(digits: str, rep_run, rng, zero_style: str = "syllable") -> list:
    syllables = []
    if rep_run is None:
        for idx, ch in enumerate(digits):
            next_d = int(digits[idx + 1]) if idx + 1 < len(digits) else None
            syllables += _digit_for_guide(int(ch), next_d, rng, zero_style)
        return syllables
    start, length, _ = rep_run
    for idx, ch in enumerate(digits):
        if idx == start:
            next_d = int(digits[idx + 1]) if idx + 1 < len(digits) else None
            if int(ch) == 7 and length == 2:
                syllables += _force_7_variant(rng)              # count 2 = နှစ်
            else:
                syllables += _digit_for_guide(int(ch), next_d, rng, zero_style)
            syllables += DIGIT_SYLLABLES[length]                  # count 2..5
            syllables.append("ခါ" if rng.random() < REPEAT_MARKER_PROB else "လုံး")
        elif start < idx < start + length:
            continue
        else:
            next_d = int(digits[idx + 1]) if idx + 1 < len(digits) else None
            syllables += _digit_for_guide(int(ch), next_d, rng, zero_style)
    return syllables


def _place_tail(rng):
    """Build the 9 digits after "09" with 1-3 place-value chunks.

    A chunk is a leading digit + trailing zeros spoken with a place suffix:
        d + "0"   -> "d ဆယ်"   (90)
        d + "00"  -> "d ရာ"    (800)
        d + "000" -> "d ထောင်"  (9000)
    Returns (digits, syllables, chunks_meta).
    """
    tail_len = 9
    n_chunks = rng.choices(list(PLACE_CHUNK_COUNT_WEIGHTS),
                           weights=list(PLACE_CHUNK_COUNT_WEIGHTS.values()), k=1)[0]
    chunks = []
    for _ in range(n_chunks):
        suffix = rng.choices(list(PLACE_SUFFIX_WEIGHTS),
                             weights=list(PLACE_SUFFIX_WEIGHTS.values()), k=1)[0]
        length = 1 + len(PLACE_SUFFIX_ZEROS[suffix])          # 2, 3, or 4 digits
        # ဆယ်: 2..9 (avoid "တစ်ဆယ်"); ရာ/ထောင်: 1..9 ("တစ်ရာ", "တစ်ထောင်" are natural)
        lead = rng.randint(2, 9) if suffix == "ဆယ်" else rng.randint(1, 9)
        chunks.append((lead, suffix, length))
    while sum(c[2] for c in chunks) > tail_len - 1 and len(chunks) > 1:
        chunks.pop()

    # Lay out chunks in random order with random gaps of single digits between
    # them (guaranteed to fit: total chunk digits <= tail_len - 1).
    rng.shuffle(chunks)
    n_rand = tail_len - sum(c[2] for c in chunks)
    cuts = sorted(rng.randint(0, n_rand) for _ in range(len(chunks)))
    gaps = [cuts[0]] + [cuts[k] - cuts[k - 1] for k in range(1, len(chunks))] + [n_rand - cuts[-1]]

    slots = []
    for k, gap in enumerate(gaps):
        for j in range(gap):
            # keep random zeros away from place chunks so the reading stays natural
            touch_chunk = (j == gap - 1 and k < len(chunks)) or (j == 0 and k > 0)
            lo = 1 if touch_chunk else 0
            slots.append(("digit", rng.randint(lo, 9)))
        if k < len(chunks):
            lead, suffix, length = chunks[k]
            slots.append(("place", lead, suffix, length))
            for _ in range(length - 1):
                slots.append(("zero",))

    digits, syllables, parts = "09", ["သု", "ည", "ကိုး"], [("d", "09")]
    for idx, it in enumerate(slots):
        if it[0] == "digit":
            digits += str(it[1])
            parts.append(("d", str(it[1])))
            nxt = None
            for j in range(idx + 1, len(slots)):
                if slots[j][0] in ("digit", "place"):
                    nxt = slots[j][1]
                    break
            syllables += _digit_for_guide(it[1], nxt, rng, "syllable")
        elif it[0] == "place":
            _, lead, suffix, length = it
            chunk = str(lead) + "0" * (length - 1)
            digits += chunk
            parts.append(("p", chunk))
            syllables += DIGIT_SYLLABLES[lead] + [suffix]
    # display hint: merge consecutive single digits, keep each place chunk separate
    segs = []
    for kind, text in parts:
        if kind == "d" and segs and segs[-1][0] == "d":
            segs[-1] = ("d", segs[-1][1] + text)
        else:
            segs.append((kind, text))
    return digits, syllables, [t for _, t in segs]


def build_prompts(speaker: str, count: int, test_count: int, seed: int) -> list:
    """Build the deterministic prompt list for one speaker.

    Indices < PLACE_BATCH_START follow the base plan (normal/slow/fast/repeat/
    grouped3/grouped4). Indices >= PLACE_BATCH_START are the place-value batch
    (ဆယ်/ရာ/ထောင်), e.g. 096690800 -> "သုည ကိုး ခြောက် ခြောက် ကိုးဆယ် ရှစ်ရာ".
    """
    if count < 1:
        raise ValueError("--count must be >= 1")
    if not (0 <= test_count < count):
        raise ValueError("--test-count must be between 0 and count-1")
    prompts = []
    for i in range(count):
        rng = random.Random(f"real:{speaker}:{seed}:{i}")
        split = "test" if i >= count - test_count else "train"
        if i >= PLACE_BATCH_START:
            digits, syllables, segs = _place_tail(rng)
            dec, unknown = tokens_to_digits(syllables)
            assert dec == digits and not unknown, (digits, syllables, dec, unknown)
            prompts.append({
                "id": f"{speaker}_{i:03d}",
                "idx": i,
                "phone": digits,
                "syllables": " ".join(syllables),
                "pattern": "place",
                "group": " ".join(segs),          # display hint: 09 4000 3 3000
                "split": split,
            })
            continue
        pattern = rng.choices(PATTERNS, weights=PATTERN_WEIGHTS, k=1)[0]
        digits = "09" + "".join(str(rng.randrange(10)) for _ in range(9))
        rep_run = None
        if pattern == "repeat":
            digits, rep_run = _inject_repeat_run(digits, 2, rng)
        zero_style = "wa" if rng.random() < ZERO_STYLE_WA_PROB else "syllable"
        syllables = _syllables_for(digits, rep_run, rng, zero_style)
        dec, unknown = tokens_to_digits(syllables)
        if dec != digits or unknown:                              # safety net (should never happen)
            syllables = []
            for ch in digits:
                syllables += _digit_syllables(int(ch), rng, zero_style)
            pattern = "normal"
            assert tokens_to_digits(syllables)[0] == digits
        prompts.append({
            "id": f"{speaker}_{i:03d}",
            "idx": i,
            "phone": digits,
            "syllables": " ".join(syllables),
            "pattern": pattern,
            "group": group_phone(digits, pattern),
            "split": split,
        })
    return prompts


# ==============================================================================
# Audio helpers
# ==============================================================================
def convert_to_wav16k(src: Path, dst: Path) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", "-f", "wav", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[:300]}")


def wav_stats(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        frames = w.readframes(n)
    x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    clip = float(np.mean(np.abs(x) >= 0.98)) if len(x) else 0.0
    return {
        "channels": nch, "sampwidth": sw, "sr": sr, "frames": n,
        "duration_s": (n / float(sr)) if sr else 0.0,
        "rms_dbfs": 20.0 * float(np.log10(max(rms, 1e-9))),
        "clip_frac": clip,
    }


# ==============================================================================
# Recorder state (prompts + metadata CSV, shared by the HTTP threads)
# ==============================================================================
class RecorderState:
    def __init__(self, speaker: str, prompts: list, out_dir, meta_path):
        self.speaker = speaker
        self.prompts = prompts
        self.by_id = {p["id"]: p for p in prompts}
        self.out_dir = Path(out_dir)
        self.meta_path = Path(meta_path)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows = {}
        if self.meta_path.exists():
            with self.meta_path.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("id"):
                        self.rows[r["id"]] = {k: r.get(k, "") for k in META_FIELDS}
        # Keep already-recorded prompts exactly as they were recorded (the prompt
        # plan may change between sessions, e.g. new pattern mix or zero style).
        for p in self.prompts:
            r = self.rows.get(p["id"])
            if r:
                for k in ("phone", "syllables", "pattern", "split"):
                    if r.get(k):
                        p[k] = r[k]
                p["group"] = group_phone(p["phone"], p["pattern"])

    def wav_path(self, pid: str) -> Path:
        return self.out_dir / f"{pid}.wav"

    def is_done(self, prompt: dict) -> bool:
        return prompt["id"] in self.rows and self.wav_path(prompt["id"]).exists()

    def done_count(self) -> int:
        return sum(1 for p in self.prompts if self.is_done(p))

    def save_row(self, prompt: dict, wav_rel: str, duration_s: float, rms_dbfs: float) -> None:
        row = {
            "id": prompt["id"], "wav": wav_rel, "phone": prompt["phone"],
            "syllables": prompt["syllables"], "speaker": self.speaker,
            "split": prompt["split"], "pattern": prompt["pattern"],
            "duration_s": f"{duration_s:.3f}", "rms_dbfs": f"{rms_dbfs:.1f}",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self.lock:
            self.rows[row["id"]] = row
            tmp = self.meta_path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=META_FIELDS)
                w.writeheader()
                for r in sorted(self.rows.values(), key=lambda x: (x.get("speaker", ""), x.get("id", ""))):
                    w.writerow({k: r.get(k, "") for k in META_FIELDS})
            os.replace(tmp, self.meta_path)


# ==============================================================================
# HTTP handler
# ==============================================================================
class Handler(BaseHTTPRequestHandler):
    state: RecorderState = None
    server_version = "myanmar-phone-number-asr-recorder/1.0"

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, ctype: str):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # quieter console
        pass

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        u = urlparse(self.path)
        st = self.state
        if u.path in ("/", "/index.html", "/recorder"):
            self._send_file(WEB_DIR / "recorder.html", "text/html; charset=utf-8")
        elif u.path == "/api/state":
            prompts = []
            for p in st.prompts:
                done = st.is_done(p)
                prompts.append({**p, "pattern_my": PATTERN_MY[p["pattern"]], "done": done,
                                "duration_s": (st.rows.get(p["id"]) or {}).get("duration_s") if done else None})
            self._send_json({"speaker": st.speaker, "count": len(prompts),
                             "done": st.done_count(), "prompts": prompts})
        elif u.path == "/api/audio":
            pid = (parse_qs(u.query).get("id") or [""])[0]
            p = st.wav_path(pid)
            if pid in st.by_id and p.exists():
                self._send_file(p, "audio/wav")
            else:
                self._send_json({"error": "not found"}, 404)
        else:
            self._send_json({"error": "not found"}, 404)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/record":
            self._send_json({"ok": False, "error": "not found"}, 404)
            return
        st = self.state
        pid = (parse_qs(u.query).get("id") or [""])[0]
        prompt = st.by_id.get(pid)
        if prompt is None:
            self._send_json({"ok": False, "error": f"unknown prompt id: {pid}"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n <= 0:
            self._send_json({"ok": False, "error": "empty body"}, 400)
            return
        if n > MAX_BODY:
            self._send_json({"ok": False, "error": "audio too large"}, 413)
            return

        body = self.rfile.read(n)
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        ext = EXT_BY_CT.get(ctype, ".webm")
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        src = TMP_DIR / f"rec_{pid}_{uuid.uuid4().hex[:8]}{ext}"
        dst = st.wav_path(pid)
        dst_tmp = st.out_dir / f".{pid}.{uuid.uuid4().hex[:6]}.tmp.wav"
        try:
            src.write_bytes(body)
            convert_to_wav16k(src, dst_tmp)
            info = wav_stats(dst_tmp)
            err = None
            if info["channels"] != 1 or info["sr"] != SAMPLE_RATE or info["sampwidth"] != 2:
                err = "conversion failed (not 16k mono s16)"
            elif info["duration_s"] < MIN_REC_S:
                err = f"အသံ တိုလွန်းတယ် ({info['duration_s']:.1f}s) — ထပ်မှတ်ပါ"
            elif info["duration_s"] > MAX_REC_S:
                err = f"အသံ ရှည်လွန်းတယ် ({info['duration_s']:.1f}s) — ထပ်မှတ်ပါ"
            elif info["rms_dbfs"] < MIN_RMS_DBFS:
                err = f"အသံ နည်းလွန်းတယ် ({info['rms_dbfs']:.0f} dBFS) — mic နဲ့ နီးနီးပြောပါ"
            elif info["clip_frac"] > MAX_CLIP_FRAC:
                err = "အသံ ကျော်နေတယ် (clipping) — mic နဲ့ နည်းနည်းဝေးပါ"
            if err:
                dst_tmp.unlink(missing_ok=True)
                self._send_json({"ok": False, "error": err}, 422)
                return
            os.replace(dst_tmp, dst)
            wav_rel = dst.relative_to(ROOT).as_posix() if dst.is_relative_to(ROOT) else str(dst)
            st.save_row(prompt, wav_rel, info["duration_s"], info["rms_dbfs"])
            done = st.done_count()
            print(f"[record] {pid} {info['duration_s']:.2f}s rms={info['rms_dbfs']:.1f} dBFS -> "
                  f"{wav_rel} ({done}/{len(st.prompts)})", flush=True)
            self._send_json({"ok": True, "id": pid, "duration_s": round(info["duration_s"], 3),
                             "rms_dbfs": round(info["rms_dbfs"], 1),
                             "done": done, "count": len(st.prompts)})
        except Exception as e:  # noqa: BLE001
            dst_tmp.unlink(missing_ok=True)
            self._send_json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
        finally:
            src.unlink(missing_ok=True)


# ==============================================================================
# Verify
# ==============================================================================
def verify(meta_path: Path) -> bool:
    meta_path = Path(meta_path)
    if not meta_path.exists():
        print(f"metadata not found: {meta_path}")
        return False
    rows, problems = [], []
    with meta_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_speaker, by_split, by_pattern = {}, {}, {}
    durs, rmss = [], []
    for r in rows:
        rid = r.get("id", "?")
        wav = Path(r.get("wav", ""))
        if not wav.is_absolute():
            wav = ROOT / wav
        if not wav.exists():
            problems.append(f"{rid}: wav missing ({wav})")
            continue
        info = wav_stats(wav)
        if info["channels"] != 1 or info["sr"] != SAMPLE_RATE or info["sampwidth"] != 2:
            problems.append(f"{rid}: not 16 kHz mono s16 ({info['channels']}ch {info['sr']}Hz {info['sampwidth'] * 8}bit)")
        try:
            dur = float(r.get("duration_s") or 0)
        except ValueError:
            dur = -1
        if abs(dur - info["duration_s"]) > 0.1:
            problems.append(f"{rid}: duration mismatch meta={dur:.2f}s file={info['duration_s']:.2f}s")
        dec, unknown = tokens_to_digits(r.get("syllables", "").split())
        if dec != r.get("phone") or unknown:
            problems.append(f"{rid}: syllables -> {dec} != phone {r.get('phone')} (unknown={unknown})")
        if r.get("split") not in ("train", "test"):
            problems.append(f"{rid}: bad split {r.get('split')!r}")
        if r.get("pattern") not in PATTERN_MY:
            problems.append(f"{rid}: bad pattern {r.get('pattern')!r}")
        durs.append(info["duration_s"])
        rmss.append(info["rms_dbfs"])
        for d, k in ((by_speaker, r.get("speaker")), (by_split, r.get("split")), (by_pattern, r.get("pattern"))):
            d[k] = d.get(k, 0) + 1
    print(f"metadata : {meta_path}")
    print(f"rows     : {len(rows)}  speakers={by_speaker}  split={by_split}  pattern={by_pattern}")
    if durs:
        print(f"duration : mean {np.mean(durs):.2f}s  min {min(durs):.2f}s  max {max(durs):.2f}s")
        print(f"level    : mean rms {np.mean(rmss):.1f} dBFS  min {min(rmss):.1f}  max {max(rmss):.1f}")
    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for p in problems:
            print("  -", p)
        print("\nverify: FAIL")
        return False
    print("\nverify: PASS")
    return True


# ==============================================================================
# CLI
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Real-voice dataset recorder (local web UI, no model needed)")
    ap.add_argument("--speaker", default="winhtike", help="speaker id used in filenames/metadata")
    ap.add_argument("--count", type=int, default=120, help="total prompts for this speaker")
    ap.add_argument("--test-count", type=int, default=20, help="last N prompts are held-out test (split=test)")
    ap.add_argument("--seed", type=int, default=2027, help="plan seed (same seed = same prompts)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--meta", default=str(DEFAULT_META))
    ap.add_argument("--list", action="store_true", help="print the prompt plan and exit")
    ap.add_argument("--verify", action="store_true", help="verify recorded files + metadata and exit")
    args = ap.parse_args()

    if args.verify:
        sys.exit(0 if verify(Path(args.meta)) else 1)

    prompts = build_prompts(args.speaker, args.count, args.test_count, args.seed)
    if args.list:
        for p in prompts:
            print(f"{p['idx']:3d} {p['id']:<18} {p['split']:<5} {p['pattern']:<6} {p['phone']}  {p['syllables']}")
        return

    state = RecorderState(args.speaker, prompts, args.out_dir, args.meta)
    Handler.state = state
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    n_test = sum(1 for p in prompts if p["split"] == "test")
    print("=" * 68)
    print("  အသံဖမ်း စုဆောင်းမှု — real-voice dataset recorder")
    print(f"  open:    http://{args.host}:{args.port}/")
    print(f"  speaker: {args.speaker} | prompts: {len(prompts)} (train {len(prompts) - n_test} / test {n_test})")
    print(f"  saved:   {state.done_count()} / {len(prompts)}")
    print(f"  output:  {state.out_dir}  +  {state.meta_path}")
    print("  Ctrl+C to stop")
    print("=" * 68, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
