#!/usr/bin/env python3
# ==============================================================================
# eval_real.py — measure real-voice accuracy of a model on recorded clips
#
# Reads data/real_metadata.csv (written by record_real_voices.py), runs every
# recorded WAV through predict_onnx.OnnxPhonePredictor (onnxruntime only, no
# PyTorch) and reports exact phone match, valid rate, digit error rate (SER),
# mean confidence and latency — grouped by split (train / held-out test),
# speaking pattern and speaker — plus an optional miss list.
#
# Usage:
#   .venv/bin/python eval_real.py                     # all speakers, all splits
#   .venv/bin/python eval_real.py --split test        # held-out test prompts only
#   .venv/bin/python eval_real.py --speaker winhtike --show-misses
#   .venv/bin/python eval_real.py --model checkpoints/myanmar_phone_asr_v3.audio.onnx
# ==============================================================================
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from predict_onnx import OnnxPhonePredictor, default_model_path  # noqa: E402


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "—"


def main():
    ap = argparse.ArgumentParser(description="Real-voice accuracy report (ONNX model)")
    ap.add_argument("--meta", default=str(ROOT / "data" / "real_metadata.csv"))
    ap.add_argument("--speaker", default=None, help="only this speaker (default: all)")
    ap.add_argument("--split", default="all", choices=["all", "train", "test"])
    ap.add_argument("--pattern", default=None, choices=["normal", "slow", "fast", "repeat", "grouped3", "grouped4", "place"])
    ap.add_argument("--model", default=None, help="ONNX model path (default: best in checkpoints/)")
    ap.add_argument("--show-misses", action="store_true", help="list every miss with reference/heard syllables")
    args = ap.parse_args()

    meta = Path(args.meta)
    if not meta.exists():
        print(f"metadata not found: {meta}\nrecord some clips first: .venv/bin/python record_real_voices.py")
        sys.exit(2)

    rows = []
    with meta.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if args.speaker and r.get("speaker") != args.speaker:
                continue
            if args.split != "all" and r.get("split") != args.split:
                continue
            if args.pattern and r.get("pattern") != args.pattern:
                continue
            wav = Path(r.get("wav", ""))
            if not wav.is_absolute():
                wav = ROOT / wav
            if wav.exists():
                rows.append((r, wav))
    if not rows:
        print("no matching recorded clips found")
        sys.exit(2)

    model_path = Path(args.model) if args.model else default_model_path()
    pred = OnnxPhonePredictor(model_path)
    print(f"model : {model_path.name} ({pred.input_kind} input)")
    print(f"clips : {len(rows)}  (speaker={args.speaker or 'all'}, split={args.split}, pattern={args.pattern or 'all'})\n")

    stats = defaultdict(lambda: {"n": 0, "exact": 0, "valid": 0, "ed": 0, "chars": 0, "conf": 0.0, "ms": 0.0})
    misses = []
    for r, wav in rows:
        res = pred.predict_file(wav)
        got = res.get("raw_digits") or ""
        ref = r["phone"]
        ed = levenshtein(got, ref)
        ok = got == ref
        for k in ("ALL", f"split={r.get('split')}", f"pattern={r.get('pattern')}", f"speaker={r.get('speaker')}"):
            s = stats[k]
            s["n"] += 1
            s["exact"] += ok
            s["valid"] += bool(res["valid"])
            s["ed"] += ed
            s["chars"] += len(ref)
            s["conf"] += res["confidence"]
            s["ms"] += res["latency_ms"]
        if not ok:
            misses.append((r, got, res))

    groups = ["ALL"]
    groups += [f"split={s}" for s in ("train", "test") if f"split={s}" in stats]
    groups += [f"pattern={p}" for p in ("normal", "slow", "fast", "repeat", "grouped3", "grouped4", "place") if f"pattern={p}" in stats]
    groups += [f"speaker={s}" for s in sorted({r.get("speaker") for r, _ in rows})]
    print(f"{'group':<26}{'n':>5}{'exact':>8}{'valid':>8}{'SER':>8}{'conf':>7}{'ms':>6}")
    print("-" * 68)
    for k in groups:
        s = stats.get(k)
        if not s or not s["n"]:
            continue
        print(f"{k:<26}{s['n']:>5}{pct(s['exact'], s['n']):>8}{pct(s['valid'], s['n']):>8}"
              f"{100.0 * s['ed'] / s['chars']:>7.1f}%{s['conf'] / s['n']:>7.2f}{s['ms'] / s['n']:>6.0f}")

    if args.show_misses:
        if misses:
            print(f"\nmisses ({len(misses)}):")
            for r, got, res in misses:
                print(f"  {r['id']:<18} ref={r['phone']}  got={got or '—':<12} conf={res['confidence']:.2f}  reason={res.get('reason')}")
                print(f"      say:   {r['syllables']}")
                print(f"      heard: {res.get('raw_syllables', '')}")
        else:
            print("\nno misses 🎉")
    return 0


if __name__ == "__main__":
    sys.exit(main())
