#!/usr/bin/env python3
# ==============================================================================
# export_onnx.py — Export the fine-tuned ConformerASR checkpoint to ONNX and
# verify that the ONNX graph reproduces the PyTorch predictions.
#
#   checkpoints/best.pt  ->  checkpoints/myanmar_phone_asr_v3.onnx (+ .meta.json)
#
# Graph contract
#   input  "features" : float32 [batch, time, 80]   CMVN-normalized log-mel
#                       (time is dynamic: any clip length, 4x subsampled inside)
#   output "logits"   : float32 [batch, enc_time, 2566]  raw CTC logits
#                       (enc_time = ceil(time / 4) for the Conformer subsampler)
#
# The mel filterbank + CMVN stay OUTSIDE the graph on purpose: they are cheap
# numpy code in predict_onnx.py (no PyTorch needed on the target device) and
# keeping them out avoids exporting STFT ops that mobile runtimes handle poorly.
#
# Verification (default: 10 clips from the held-out validation split)
#   * numpy feature pipeline (predict_onnx.py) vs torchaudio  -> max abs diff
#   * ONNX logits vs PyTorch logits                           -> max abs diff, cosine
#   * decoded phone / syllables / validity / confidence       -> must be IDENTICAL
#   * embedded constants in predict_onnx.py vs phone_rules.py / base_model
# Exit code 0 only if every check passes.
#
# Usage:
#   .venv/bin/python export_onnx.py
#   .venv/bin/python export_onnx.py --ckpt checkpoints/best.pt --n-verify 10
# ==============================================================================
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

import asr_utils as U
import phone_rules as R
import predict_onnx as PO
import train as T
from predict import PhonePredictor

DEFAULT_CKPT = ROOT / "checkpoints" / "best.pt"
DEFAULT_OUT = ROOT / "checkpoints" / "myanmar_phone_asr_v3.onnx"
OPSET = 17
# ONNX Runtime and PyTorch do not evaluate the same kernels in the same order,
# so logits are not expected to be bit-identical — only numerically equivalent.
TOL_FEATURE_MAX = 1e-3
TOL_LOGIT_MAX = 1e-2
TOL_LOGIT_COS = 0.9999
TOL_TOKEN_CONF = 1e-3
TOL_CONF = 1e-4


class LogitsOnly(nn.Module):
    """Expose only the CTC logits: features -> logits (drops enc_lens tuple)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, xs):
        logits, _ = self.model(xs)
        return logits


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 0. Consistency of the standalone runtime's embedded constants
# ==============================================================================
def check_embedded_constants():
    token2id, id2token = U.load_vocab()
    expected_ids = R.allowed_ctc_token_ids(token2id)
    checks = {
        "allowed_ids_match_vocab": PO.ALLOWED_IDS == expected_ids,
        "id2token_match_vocab": all(PO.ID2TOKEN[i] == id2token[i] for i in expected_ids)
                                and len(PO.ID2TOKEN) == len(expected_ids),
    }
    cmvn = json.loads((ROOT / "base_model" / "cmvn.json").read_text(encoding="utf-8"))
    checks["cmvn_mean_match"] = bool(np.array_equal(PO.CMVN_MEAN, np.array(cmvn["mean"], dtype=np.float32)))
    checks["cmvn_std_match"] = bool(np.array_equal(PO.CMVN_STD, np.array(cmvn["std"], dtype=np.float32)))
    # Parser / validator copies in predict_onnx.py vs phone_rules.py
    parser_cases = [
        ["သု", "ည", "ကိုး", "နှစ်"], ["ခု", "နှစ်", "လေး"], ["ခုနှစ်"], ["ခွင်", "ခွန်", "ဝ", "နစ်"],
        ["ကိုး", "ငါး", "ဆယ်"], ["နှစ်", "ရာ", "သုံး"], ["ကိုး", "ထောင်"], ["ငါး", "နှစ်", "လုံး"],
        ["ကိုး", "သုံး", "ခါ"], ["ဆယ်"], ["သု", "ည", "သုံး", "လုံး"], ["ခု", "နစ်", "ငါး", "လုံး"],
        ["သု", "ည", "ကိုး", "တစ်", "နှစ်", "သုံး", "လေး", "ငါး", "ခြောက်", "ခု", "နှစ်", "ရှစ်", "ကိုး"],
    ]
    checks["tokens_to_digits_match"] = all(
        PO.tokens_to_digits(c) == R.tokens_to_digits(c) for c in parser_cases
    )
    phone_cases = ["", "09", "0912345", "091234567", "0912345678", "09123456789", "091234567890",
                   "08123456789", "09abc45678", "0991234567"]
    checks["validate_phone_match"] = all(PO.validate_phone(p) == R.validate_phone(p) for p in phone_cases)
    return checks


# ==============================================================================
# 1. Export
# ==============================================================================
def export_model(pred: PhonePredictor, out_path: Path, sample_wav: np.ndarray) -> float:
    """Export features -> logits with a dynamic time axis. Returns export seconds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrap = LogitsOnly(pred.model).eval()
    # .clone() out of inference mode: inference tensors cannot be saved for backward
    x0 = pred.feats(sample_wav).clone()
    t0 = time.time()
    torch.onnx.export(
        wrap, (x0,), str(out_path),
        opset_version=OPSET, dynamo=False,
        input_names=["features"], output_names=["logits"],
        dynamic_axes={"features": {1: "time"}, "logits": {1: "enc_time"}},
        do_constant_folding=True,
    )
    return time.time() - t0


def add_metadata(out_path: Path, props: dict):
    """Attach metadata_props to the ONNX file (re-running replaces existing keys)."""
    import onnx
    model = onnx.load(str(out_path))
    merged = {p.key: p.value for p in model.metadata_props}
    merged.update({k: str(v) for k, v in props.items()})
    del model.metadata_props[:]
    for k, v in merged.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.save(model, str(out_path))


# ==============================================================================
# 2. Verification
# ==============================================================================
def pick_verify_clips(rows, n: int):
    """Deterministic spread across the held-out validation split (same split as train.py)."""
    _, val_ids = T.stratified_split(rows, val_frac=0.1, seed=42)
    by_id = {r["id"]: r for r in rows}
    if n >= len(val_ids):
        chosen = list(val_ids)
    else:
        idx = sorted({int(round(k * (len(val_ids) - 1) / (n - 1))) for k in range(n)})
        chosen = [val_ids[i] for i in idx]
    return [by_id[i] for i in chosen], len(val_ids)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def verify(pred: PhonePredictor, onnx_pred: PO.OnnxPhonePredictor, clips):
    import onnxruntime as ort
    results, all_ok = [], True
    for row in clips:
        wav = U.load_audio_16k(ROOT / row["wav"])

        # --- features: torchaudio reference vs standalone numpy
        xt = pred.feats(wav)                                  # (1, T, 80) torch
        xn = PO.logmel_cmvn(wav)                              # (1, T, 80) numpy
        feat_diff = float(np.abs(xt.numpy() - xn).max()) if xt.shape == xn.shape else float("inf")

        # --- logits: PyTorch vs ONNX (run ONNX on the standalone numpy features)
        with torch.inference_mode():
            t_logits, enc_lens = pred.model(xt)
        t_lg = t_logits[0, : int(enc_lens[0])].numpy()
        o_lg = onnx_pred.logits(xn)
        L = min(len(t_lg), len(o_lg))
        logit_diff = float(np.abs(t_lg[:L] - o_lg[:L]).max()) if t_lg.shape == o_lg.shape else float("inf")
        cos = cosine(t_lg[:L], o_lg[:L])

        # --- end-to-end predictions: PyTorch PhonePredictor vs standalone ONNX path
        ref = pred.predict_array(wav)
        got = onnx_pred.predict_array(wav)
        same = (
            ref["valid"] == got["valid"] and ref["phone"] == got["phone"]
            and ref["raw_digits"] == got["raw_digits"]
            and ref["raw_syllables"] == got["raw_syllables"]
            and ref["n_tokens"] == got["n_tokens"]
        )
        tc_diff = max((abs(a - b) for a, b in zip(ref["token_confidences"], got["token_confidences"])), default=0.0)
        conf_diff = abs(ref["confidence"] - got["confidence"])
        ok = (same and feat_diff <= TOL_FEATURE_MAX and logit_diff <= TOL_LOGIT_MAX
              and cos >= TOL_LOGIT_COS and tc_diff <= TOL_TOKEN_CONF and conf_diff <= TOL_CONF)
        all_ok = all_ok and ok
        results.append({
            "id": row["id"], "engine": row["engine"], "voice": row["voice"], "wav": row["wav"],
            "ground_truth": row["phone"],
            "torch_digits": ref["raw_digits"], "onnx_digits": got["raw_digits"],
            "valid": got["valid"], "phone": got["phone"],
            "correct": bool(got["valid"] and got["phone"] == row["phone"]),
            "confidence_torch": ref["confidence"], "confidence_onnx": got["confidence"],
            "n_tokens": got["n_tokens"], "enc_frames": int(o_lg.shape[0]), "feat_frames": int(xn.shape[1]),
            "feature_max_abs_diff": feat_diff, "logits_max_abs_diff": logit_diff, "logits_cosine": cos,
            "token_conf_max_abs_diff": round(tc_diff, 6), "confidence_abs_diff": round(conf_diff, 6),
            "identical": bool(same), "pass": bool(ok),
        })
        print(f"  {row['id']:<16} {row['engine']:<6} gt={row['phone']} torch={ref['raw_digits']} "
              f"onnx={got['raw_digits']} conf={got['confidence']:.4f} "
              f"| dFeat={feat_diff:.1e} dLogit={logit_diff:.4f} cos={cos:.6f} "
              f"dConf={conf_diff:.1e} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return results, all_ok


# ==============================================================================
# Main
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Export v3 checkpoint to ONNX and verify vs PyTorch")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="PyTorch checkpoint (default checkpoints/best.pt)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output .onnx path")
    ap.add_argument("--n-verify", type=int, default=10, help="number of validation clips to verify")
    ap.add_argument("--skip-export", action="store_true", help="reuse an existing .onnx and only verify")
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort

    ckpt, out_path = Path(args.ckpt), Path(args.out)
    print(f"[1/5] loading checkpoint {ckpt.name} (CPU) ...", flush=True)
    pred = PhonePredictor(ckpt, device="cpu")

    rows = T.load_rows()
    clips, n_val = pick_verify_clips(rows, args.n_verify)
    print(f"      dataset {len(rows)} clips | val split {n_val} clips | verifying {len(clips)}", flush=True)

    print("[2/5] checking standalone runtime constants vs phone_rules.py / base_model ...", flush=True)
    const_checks = check_embedded_constants()
    for k, v in const_checks.items():
        print(f"      {k}: {'OK' if v else 'MISMATCH'}")
    const_ok = all(const_checks.values())

    export_s = 0.0
    if not args.skip_export:
        sample_wav = U.load_audio_16k(ROOT / clips[0]["wav"])
        print(f"[3/5] exporting ONNX (opset {OPSET}, dynamic time axis) -> {out_path} ...", flush=True)
        export_s = export_model(pred, out_path, sample_wav)
        print(f"      exported in {export_s:.1f}s | {out_path.stat().st_size / 1e6:.1f} MB", flush=True)
    else:
        print(f"[3/5] skipping export, reusing {out_path}", flush=True)

    print("[4/5] validating graph with onnx.checker ...", flush=True)
    om = onnx.load(str(out_path))
    onnx.checker.check_model(om)

    onnx_pred = PO.OnnxPhonePredictor(out_path, providers=["CPUExecutionProvider"])
    print(f"      opset {[o.version for o in om.opset_import]} | ir {om.ir_version} | providers {onnx_pred.providers}")
    print(f"      input  {onnx_pred.input_name} {[(d.dim_param or d.dim_value) for d in om.graph.input[0].type.tensor_type.shape.dim]}")
    print(f"      output {onnx_pred.output_name} {[(d.dim_param or d.dim_value) for d in om.graph.output[0].type.tensor_type.shape.dim]}")

    print(f"[5/5] verifying {len(clips)} validation clips: ONNX+standalone numpy vs PyTorch ...", flush=True)
    results, preds_ok = verify(pred, onnx_pred, clips)
    n_identical = sum(r["identical"] for r in results)
    n_pass = sum(r["pass"] for r in results)
    all_ok = bool(const_ok and preds_ok and n_identical == len(clips))

    meta = {
        "project": "myanmar-phone-number-asr",
        "onnx_file": out_path.name,
        "sha256": sha256_of(out_path),
        "size_bytes": out_path.stat().st_size,
        "opset": OPSET,
        "ir_version": om.ir_version,
        "exporter": "torch.onnx.export (legacy TorchScript exporter, dynamo=False)",
        "input": {"name": onnx_pred.input_name, "dtype": "float32", "shape": ["batch", "time", PO.N_MELS],
                  "note": "CMVN-normalized log-mel features; time is dynamic"},
        "output": {"name": onnx_pred.output_name, "dtype": "float32", "shape": ["batch", "enc_time", 2566],
                   "note": "raw CTC logits; enc_time = ceil(time / 4) (Conformer subsampling)"},
        "subsampling": 4,
        "feature_config": {"sample_rate": PO.SAMPLE_RATE, "n_fft": PO.N_FFT, "win_length": PO.WIN_LENGTH,
                           "hop_length": PO.HOP_LENGTH, "n_mels": PO.N_MELS, "mel_scale": "htk",
                           "norm": None, "center": True, "pad_mode": "reflect", "window": "hann (periodic)",
                           "power": 2.0, "log_eps": PO.LOG_EPS, "cmvn": "base_model/cmvn.json"},
        "allowed_token_ids": PO.ALLOWED_IDS,
        "n_allowed_tokens": len(PO.ALLOWED_IDS),
        "checkpoint": {"path": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
                       "sha256": sha256_of(ckpt), "epoch": pred.meta.get("epoch"),
                       "metrics": pred.meta.get("metrics")},
        "environment": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "constants_check": const_checks,
        "verification": {
            "split": "train.stratified_split(rows, val_frac=0.1, seed=42) -> val ids (held-out)",
            "n_clips": len(clips), "n_identical_predictions": n_identical, "n_pass": n_pass,
            "all_identical": n_identical == len(clips), "all_pass": all_ok,
            "tolerance": {"feature_max_abs_diff": TOL_FEATURE_MAX, "logits_max_abs_diff": TOL_LOGIT_MAX,
                          "logits_cosine_min": TOL_LOGIT_COS, "token_conf_max_abs_diff": TOL_TOKEN_CONF,
                          "confidence_abs_diff": TOL_CONF},
            "max_feature_abs_diff": max(r["feature_max_abs_diff"] for r in results),
            "max_logits_abs_diff": max(r["logits_max_abs_diff"] for r in results),
            "min_logits_cosine": min(r["logits_cosine"] for r in results),
            "max_token_conf_abs_diff": max(r["token_conf_max_abs_diff"] for r in results),
            "clips": results,
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = out_path.with_suffix(".meta.json")

    # Embed a compact summary in the ONNX file itself (travels with the model).
    metrics = pred.meta.get("metrics") or {}
    val_exact = metrics.get("val_exact", metrics.get("exact_match"))
    add_metadata(out_path, {
        "project": "myanmar-phone-number-asr",
        "source": "https://github.com/kowinhtike/myanmar-phone-number-asr",
        "base_model": "freococo/myanmar_asr",
        "license": "apache-2.0",
        "checkpoint_epoch": pred.meta.get("epoch"),
        "val_exact_match": val_exact,
        "input": "features [batch, time, 80] float32 (log-mel 80 + CMVN)",
        "output": "logits [batch, enc_time, 2566] float32 (CTC, blank=0)",
        "allowed_token_ids": ",".join(str(i) for i in PO.ALLOWED_IDS),
        "feature_config": "sr=16000 n_fft=400 win=400 hop=160 n_mels=80 htk reflect hann power=2 log_eps=1e-5 cmvn",
    })
    # Metadata lives inside the .onnx file, so hash/size must be taken AFTER embedding it.
    meta["sha256"] = sha256_of(out_path)
    meta["size_bytes"] = out_path.stat().st_size
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 78)
    print(f"result: constants={'OK' if const_ok else 'FAIL'} | identical {n_identical}/{len(clips)} | "
          f"max dFeat={meta['verification']['max_feature_abs_diff']:.2e} | "
          f"max dLogit={meta['verification']['max_logits_abs_diff']:.4f} | "
          f"min cos={meta['verification']['min_logits_cosine']:.6f}")
    print(f"meta: {meta_path}")
    if not all_ok:
        print("VERIFICATION FAILED")
        sys.exit(1)
    print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()
