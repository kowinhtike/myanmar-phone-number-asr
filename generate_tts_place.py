#!/usr/bin/env python3
# ==============================================================================
# generate_tts_place.py — place-value TTS augmentation for v4
#
# The main TTS dataset (generate_tts_dataset.py, 3,823 clips) has NO place-value
# readings at all ("ကိုးဆယ်" 90 / "ရှစ်ရာ" 800 / "ကိုးထောင်" 9000), so the model
# only knows them from base-model pretraining. This script generates a small
# edge-tts set using the SAME phone/syllable plan as the recorder's batch 2
# (`record_real_voices._place_tail`), so real + TTS place clips match.
#
# Metadata keeps the tokenized syllables ("သု ည ကိုး လေး ထောင် …") for the
# CTC targets; the TTS input text joins words the way people actually speak
# ("သုည ကိုး လေးထောင် …").
#
# Usage:
#   .venv/bin/python generate_tts_place.py --num-clips 550 --workers 4
#   .venv/bin/python generate_tts_place.py --verify
# ==============================================================================
import argparse
import asyncio
import csv
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from phone_rules import SAMPLE_RATE, tokens_to_digits
from record_real_voices import _place_tail

EDGE_VOICES = ["my-MM-NilarNeural", "my-MM-ThihaNeural"]
META_FIELDS = ["id", "wav", "phone", "syllables", "engine", "voice", "tts_rate",
               "speed", "snr_db", "duration_s"]


def tts_text(syllables: str) -> str:
    """Tokenized syllables -> natural TTS text (join သုည, ခုနှစ်, and place words)."""
    toks = syllables.split()
    out = []
    i = 0
    while i < len(toks):
        if toks[i] == "သု" and i + 1 < len(toks) and toks[i + 1] == "ည":
            out.append("သုည")
            i += 2
        elif toks[i] == "ခု" and i + 1 < len(toks) and toks[i + 1] in ("နှစ်", "နစ်"):
            out.append("ခု" + toks[i + 1])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    joined = []
    for w in out:
        if w in ("ဆယ်", "ရာ", "ထောင်") and joined:
            joined[-1] += w
        else:
            joined.append(w)
    return " ".join(joined)


def make_plan(args):
    plan = []
    for i in range(args.num_clips):
        rng = random.Random(f"tts_place:{args.seed}:{i}")
        digits, syllables, _ = _place_tail(rng)
        dec, unknown = tokens_to_digits(syllables)
        if dec != digits or unknown:
            raise RuntimeError(f"plan mismatch at {i}: {digits} {syllables}")
        voice = rng.choice(args.edge_voices)
        tts_rate = rng.randrange(args.rate_min, args.rate_max + 1, 5)
        plan.append({
            "id": f"{args.id_prefix}{i:05d}",
            "phone": digits,
            "syllables": " ".join(syllables),
            "text": tts_text(" ".join(syllables)),
            "engine": "edge",
            "voice": voice,
            "tts_rate": tts_rate,
            "speed": round(rng.uniform(args.speed_min, args.speed_max), 3),
            "snr_db": round(rng.uniform(args.snr_min, args.snr_max), 1),
        })
    return plan


def synth_edge(text, voice, rate, out_path):
    import edge_tts

    async def _run():
        comm = edge_tts.Communicate(text, voice, rate=f"{rate:+d}%")
        await comm.save(str(out_path))

    asyncio.run(_run())
    if not out_path.exists() or out_path.stat().st_size < 1000:
        raise RuntimeError("edge-tts produced an empty file")


def decode_with_speed(src_path, speed, sr=SAMPLE_RATE):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src_path)]
    if abs(speed - 1.0) > 1e-3:
        cmd += ["-af", f"atempo={speed:.4f}"]
    cmd += ["-ar", str(sr), "-ac", "1", "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def add_noise_and_gain(x, snr_db, rng):
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    y = x + rng.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
    y = y * rng.uniform(0.6, 1.0)
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def process_clip(spec, args, wav_dir, tmp_root, sem):
    out_wav = wav_dir / f"{spec['id']}.wav"

    def _rel(path):
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    if out_wav.exists() and not args.force:
        return {**spec, "wav": _rel(out_wav),
                "duration_s": round(sf.info(str(out_wav)).duration, 3)}
    last_err = None
    for attempt in range(1, args.max_retries + 1):
        src = tmp_root / f"worker_{threading.get_ident()}.mp3"
        try:
            with sem:
                synth_edge(spec["text"], spec["voice"], spec["tts_rate"], src)
            audio = decode_with_speed(src, spec["speed"])
            dur = len(audio) / SAMPLE_RATE
            if dur < args.min_dur:
                raise RuntimeError(f"too short: {dur:.2f}s")
            if dur > args.max_dur:
                raise RuntimeError(f"too long: {dur:.2f}s")
            rng = np.random.default_rng(int(spec["id"].split("_")[-1]) + args.seed * 1000)
            audio = add_noise_and_gain(audio, spec["snr_db"], rng)
            sf.write(str(out_wav), audio, SAMPLE_RATE, subtype="PCM_16")
            return {**spec, "wav": _rel(out_wav), "duration_s": round(dur, 3)}
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < args.max_retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"{spec['id']} failed after {args.max_retries} tries: {last_err}")


def write_meta(path, rows):
    by_id = {r["id"]: r for r in rows}
    ordered = [by_id[k] for k in sorted(by_id)]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        for r in ordered:
            w.writerow({k: r.get(k, "") for k in META_FIELDS})
    tmp.replace(path)


def verify(meta_path: Path, wav_dir: Path) -> bool:
    if not meta_path.exists():
        print(f"metadata not found: {meta_path}")
        return False
    rows = list(csv.DictReader(open(meta_path, newline="", encoding="utf-8")))
    problems = []
    for r in rows:
        wav = Path(r["wav"]) if Path(r["wav"]).is_absolute() else ROOT / r["wav"]
        if not wav.exists():
            problems.append(f"{r['id']}: missing wav")
            continue
        dec, unk = tokens_to_digits(r["syllables"].split())
        if dec != r["phone"] or unk:
            problems.append(f"{r['id']}: {dec} != {r['phone']} ({unk})")
    print(f"rows: {len(rows)} | problems: {len(problems)}")
    for p in problems[:10]:
        print("  -", p)
    print("verify:", "PASS" if not problems else "FAIL")
    return not problems


def main():
    ap = argparse.ArgumentParser(description="Place-value TTS augmentation (edge-tts)")
    ap.add_argument("--num-clips", type=int, default=550)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--id-prefix", default="place_")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "tts_place_wavs"))
    ap.add_argument("--meta", default=str(ROOT / "data" / "tts_place_metadata.csv"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--edge-voices", nargs="+", default=EDGE_VOICES)
    ap.add_argument("--rate-min", type=int, default=-10)
    ap.add_argument("--rate-max", type=int, default=35)
    ap.add_argument("--speed-min", type=float, default=0.85)
    ap.add_argument("--speed-max", type=float, default=1.35)
    ap.add_argument("--snr-min", type=float, default=20.0)
    ap.add_argument("--snr-max", type=float, default=35.0)
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=10.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    meta_path = Path(args.meta)
    wav_dir = Path(args.out_dir)
    if args.verify:
        ok = verify(meta_path, wav_dir)
        sys.exit(0 if ok else 1)
    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = ROOT / ".cache" / "tts_place"
    tmp_root.mkdir(parents=True, exist_ok=True)

    plan = make_plan(args)
    if args.dry_run:
        for p in plan[:5]:
            print(p["id"], p["phone"], "|", p["syllables"], "| text:", p["text"])
        print("plan clips:", len(plan))
        return
    print(f"generating {len(plan)} place-value TTS clips with {args.workers} workers ...", flush=True)
    sem = threading.Semaphore(4)
    rows, failed = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_clip, spec, args, wav_dir, tmp_root, sem): spec for spec in plan}
        done = 0
        for fut in as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failed.append(str(e)[:160])
            done += 1
            if done % 50 == 0 or done == len(plan):
                print(f"  {done}/{len(plan)} ({time.time() - t0:.0f}s) failed={len(failed)}", flush=True)
    write_meta(meta_path, rows)
    print(f"metadata -> {meta_path} ({len(rows)} rows) in {time.time() - t0:.0f}s")
    if failed:
        print(f"FAILED {len(failed)} clips (re-run to retry, existing wavs are skipped):")
        for f in failed[:10]:
            print("  -", f)
    verify(meta_path, wav_dir)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
