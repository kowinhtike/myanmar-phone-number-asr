#!/usr/bin/env python3
# ==============================================================================
# setup_base.py — Phase 1
#   1) Download freococo/myanmar_asr into base_model/ (if missing) + verify files
#   2) Verify vocab.json digit tokens (0-9 syllable mapping)
#   3) Sanity inference on base_model/example.mp3 (greedy CTC decode)
#
# Usage:
#   .venv/bin/python setup_base.py                 # auto device (mps)
#   .venv/bin/python setup_base.py --device cpu
#   .venv/bin/python setup_base.py --force-download
# ==============================================================================
import argparse
import difflib
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
import asr_utils as U

REPO = "freococo/myanmar_asr"
BASE_DIR = ROOT / "base_model"
HF_BASE = f"https://huggingface.co/{REPO}/resolve/main"

# file -> expected size in bytes (from HuggingFace API)
FILES = {
    "model.py": 12006,
    "transcribe.py": 5741,
    "config.json": 547,
    "vocab.json": 60989,
    "cmvn.json": 3845,
    "preprocessor_config.json": 264,
    "requirements.txt": 72,
    "README.md": 6059,
    "example.mp3": 25056,
    "model.safetensors": 95056552,
}
MODEL_SHA256 = "d4d6b5b69c804db6043f3fc322c4e53f1996b274a55a0f7b260d15db812c541a"

# README reference output for example.mp3
REFERENCE_TEXT = "စစ် ကောင် စီ အ တွက် လေ ယာဉ် ဆီ ရောင်း ချ ဖြန့် ဖြူး ပေး နေ တဲ့ လူ"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(name: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{HF_BASE}/{name}"
    print(f"  downloading {name} ...", end="", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "myanmar-asr-digits/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    print(f" {dest.stat().st_size / 1e6:.1f} MB")


def ensure_files(force: bool = False) -> dict:
    """Download missing/corrupt files and verify sizes."""
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, size in FILES.items():
        dest = BASE_DIR / name
        need = force or not dest.exists() or dest.stat().st_size != size
        if need:
            download_file(name, dest)
        ok = dest.exists() and dest.stat().st_size == size
        status[name] = {"size": dest.stat().st_size if dest.exists() else 0, "expected": size, "ok": ok}
        print(f"  [{'OK' if ok else 'FAIL'}] {name:28s} {status[name]['size']:>10,d} bytes")
    return status


def verify_weights() -> bool:
    digest = sha256_of(BASE_DIR / "model.safetensors")
    ok = digest == MODEL_SHA256
    print(f"  [{'OK' if ok else 'FAIL'}] model.safetensors sha256 {digest[:16]}...")
    return ok


def verify_vocab() -> dict:
    token2id, id2token = U.load_vocab(BASE_DIR / "vocab.json")
    print(f"  vocab size: {len(token2id)}")
    blank_ok = id2token.get(U.BLANK_ID) == "<blank>" and token2id.get("<blank>") == U.BLANK_ID
    print(f"  [{'OK' if blank_ok else 'FAIL'}] <blank> id = {U.BLANK_ID}")
    digit_ids = U.digit_token_ids(token2id)
    print("  digit -> syllable(s) -> allowed ids :")
    roundtrip_ok = True
    for d in range(10):
        expected = list(U.DIGIT_SYLLABLES[d])
        for v in U.DIGIT_SYLLABLE_VARIANTS.get(d, []):
            expected += v
        ids = digit_ids[d]
        label = " | ".join(" ".join(x) for x in [U.DIGIT_SYLLABLES[d]] + U.DIGIT_SYLLABLE_VARIANTS.get(d, []))
        print(f"    {d} : {label:16s} -> {ids}")
        if len(expected) != len(ids) or any(id2token.get(i) != s or i == U.BLANK_ID
                                            for s, i in zip(expected, ids)):
            roundtrip_ok = False
    print(f"  [{'OK' if roundtrip_ok else 'FAIL'}] digit ids round-trip to expected syllables, not <blank>")
    allowed = U.allowed_ctc_token_ids(token2id)
    print(f"  allowed CTC token ids ({len(allowed)}): {allowed}")
    print(f"  7-variant config: prob={U.DIGIT7_VARIANT_PROB}, weights={U.DIGIT7_VARIANT_WEIGHTS}")
    return {"vocab_size": len(token2id), "digit_ids": {str(k): v for k, v in digit_ids.items()},
            "digit7_variants": {k: token2id.get(k) for k in ("ခွင်", "ခွန်")},
            "allowed_ctc_token_ids": allowed,
            "blank_ok": blank_ok, "roundtrip_ok": roundtrip_ok}


def sanity_inference(device: str) -> dict:
    model = U.load_asr_model(BASE_DIR, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  loaded ConformerASR: {n_params:,} params on {device}")

    feats = U.LogMelCMVN(BASE_DIR / "cmvn.json")
    wav = U.load_audio_16k(BASE_DIR / "example.mp3")
    _, id2token = U.load_vocab(BASE_DIR / "vocab.json")

    def _run(w):
        t0 = time.perf_counter()
        x = feats(w).to(device)
        with torch.inference_mode():
            logits, enc_lens = model(x)
            ids = torch.argmax(logits, dim=-1)[0, :int(enc_lens[0])].cpu().tolist()
        ms = (time.perf_counter() - t0) * 1000
        return U.greedy_ctc_decode(ids, id2token), ms

    print(f"  audio: {len(wav) / U.SAMPLE_RATE:.2f}s")
    tokens, ms = _run(wav)
    text = " ".join(tokens)
    ref = REFERENCE_TEXT.split()
    ratio = difflib.SequenceMatcher(a=tokens, b=ref).ratio()
    print(f"  output ({ms:.0f} ms): {text}")
    print(f"  match vs README reference: {ratio * 100:.1f}% "
          f"({sum(1 for a, b in zip(tokens, ref) if a == b)}/{len(ref)} exact-position)")

    # informational: with 0.3s silence padding (guardrail #4) — trailing pad can drop the last syllable
    pad_tokens, _ = _run(U.pad_silence(wav, 0.3))
    pad_ratio = difflib.SequenceMatcher(a=pad_tokens, b=ref).ratio()
    print(f"  info: with 0.3s pad -> {pad_ratio * 100:.1f}% match: {' '.join(pad_tokens)}")

    return {"device": device, "params": n_params, "text": text, "reference": REFERENCE_TEXT,
            "match_ratio": round(ratio, 4), "latency_ms": round(ms, 1),
            "pad_0_3_text": " ".join(pad_tokens), "pad_0_3_match_ratio": round(pad_ratio, 4)}


def main():
    ap = argparse.ArgumentParser(description="Phase 1 — base model setup & sanity check")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    device = U.pick_device(args.device)

    print("=" * 70)
    print("Phase 1 — setup_base.py")
    print("=" * 70)

    print("\n[1/4] Files in base_model/")
    files_status = ensure_files(force=args.force_download)
    weights_ok = verify_weights()

    print("\n[2/4] vocab.json digit token check")
    vocab_status = verify_vocab()

    print(f"\n[3/4] Sanity inference on example.mp3 (device={device})")
    inf = sanity_inference(device)

    print("\n[4/4] Summary")
    files_ok = all(v["ok"] for v in files_status.values())
    all_ok = files_ok and weights_ok and vocab_status["blank_ok"] and vocab_status["roundtrip_ok"]
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "repo": REPO,
        "torch": torch.__version__,
        "device": device,
        "files_ok": files_ok,
        "weights_ok": weights_ok,
        "vocab": vocab_status,
        "inference": inf,
        "passed": all_ok,
    }
    (BASE_DIR / "setup_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  report -> base_model/setup_report.json")
    print(f"  RESULT: {'PASS' if all_ok else 'FAIL'}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
