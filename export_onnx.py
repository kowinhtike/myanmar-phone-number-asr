#!/usr/bin/env python3
# ==============================================================================
# export_onnx.py — Export the fine-tuned ConformerASR checkpoint to ONNX and
# verify that the ONNX graphs reproduce the PyTorch predictions.
#
#   checkpoints/best.pt
#     ├─> checkpoints/myanmar_phone_asr_v3.onnx              fp32 · features input
#     ├─> checkpoints/myanmar_phone_asr_v3.audio.onnx        fp32 · raw-audio input
#     ├─> checkpoints/myanmar_phone_asr_v3.int8.onnx         int8 · features input
#     └─> checkpoints/myanmar_phone_asr_v3.audio.int8.onnx   int8 · raw-audio input
#   each with a sidecar <name>.meta.json (sha256, graph signature, verification)
#
# Graph contracts (all: opset 17, batch = 1, dynamic time)
#   features variant : input  "features" float32 [batch, time, 80]   CMVN-normalized log-mel
#                      output "logits"   float32 [batch, enc_time, 2566]
#   audio variant    : input  "audio"    float32 [batch, samples]    raw 16 kHz mono waveform
#                      output "logits"   float32 [batch, enc_time, 2566]
#                             "features" float32 [batch, time, 80]    (for debugging / parity)
#                      log-mel + CMVN are computed INSIDE the graph with a fixed Conv1d STFT
#                      + MatMul mel filterbank + log + CMVN (only Conv/Pad/MatMul/Log ops —
#                      portable to mobile runtimes; no STFT/DFT op needed).
#   enc_time = ceil(time / 4)  (Conformer subsampling)
#
# int8 builds: onnxruntime dynamic quantization (QInt8 weights, per-channel, MatMul/Gemm
# only — STFT Conv and the mel MatMul stay fp32 so features are unchanged).
#
# Verification (default: 10 clips from the held-out validation split; --full-val: all 382)
#   * fp32: features vs torchaudio (tolerance), logits vs PyTorch (tolerance + cosine),
#           decoded phone / syllables / validity / confidence IDENTICAL to PhonePredictor
#   * int8: decoded phone / syllables / validity IDENTICAL to PhonePredictor (logits and
#           confidences are reported but not tolerance-checked — quantization shifts them)
#   * embedded constants in predict_onnx.py vs phone_rules.py / base_model
# Exit code 0 only if every check passes.
#
# Usage:
#   .venv/bin/python export_onnx.py
#   .venv/bin/python export_onnx.py --full-val           # + full 382-clip val metrics
#   .venv/bin/python export_onnx.py --skip-export        # re-verify existing files only
#   .venv/bin/python export_onnx.py --no-int8            # fp32 builds only
# ==============================================================================
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio.functional import melscale_fbanks

import asr_utils as U
import phone_rules as R
import predict_onnx as PO
import train as T
from predict import PhonePredictor

DEFAULT_CKPT = ROOT / "checkpoints" / "best.pt"
DEFAULT_OUT = ROOT / "checkpoints" / "myanmar_phone_asr_v3.onnx"
DEFAULT_OUT_AUDIO = ROOT / "checkpoints" / "myanmar_phone_asr_v3.audio.onnx"
DEFAULT_OUT_INT8 = ROOT / "checkpoints" / "myanmar_phone_asr_v3.int8.onnx"
DEFAULT_OUT_AUDIO_INT8 = ROOT / "checkpoints" / "myanmar_phone_asr_v3.audio.int8.onnx"
OPSET = 17

# ONNX Runtime and PyTorch do not evaluate the same kernels in the same order, so
# logits are not expected to be bit-identical — only numerically equivalent.
TOL_FEATURE_MAX = 1e-3          # features: numpy port (predict_onnx) vs torchaudio
TOL_FEATURE_AUDIO_MAX = 2e-3    # features: Conv1d-STFT inside the graph vs torchaudio FFT
TOL_LOGIT_MAX = 1e-2
TOL_LOGIT_COS = 0.9999
TOL_TOKEN_CONF = 1e-3
TOL_CONF = 1e-4
MEL_MATMUL_NODE = "/feats/MatMul"   # kept fp32 when quantizing the audio graph


# ==============================================================================
# Graph wrappers
# ==============================================================================
class LogitsOnly(nn.Module):
    """features -> logits (drops the enc_lens tuple)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, xs):
        logits, _ = self.model(xs)
        return logits


class AudioFeatures(nn.Module):
    """torchaudio MelSpectrogram + log + CMVN expressed with portable ONNX ops.

    STFT is a fixed Conv1d (kernel 400, stride 160, 402 output channels = 201 cos + 201 sin
    rows, weights = periodic Hann window x cos/sin), power = re^2 + im^2, mel = power @ fb,
    log(clamp(min=1e-5)), CMVN. Matches torchaudio to ~1e-3 on normalized features.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor,
                 sr: int = 16000, n_fft: int = 400, win: int = 400, hop: int = 160, n_mels: int = 80):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.n_freqs = n_fft // 2 + 1
        window = torch.hann_window(win)
        n = torch.arange(win, dtype=torch.float32)
        k = torch.arange(self.n_freqs, dtype=torch.float32)
        ang = 2.0 * math.pi * k[:, None] * n[None, :] / n_fft
        wcos = window[None, :] * torch.cos(ang)
        wsin = -window[None, :] * torch.sin(ang)
        self.register_buffer("stft_w", torch.cat([wcos, wsin], 0)[:, None, :].contiguous())
        self.register_buffer("fb", melscale_fbanks(self.n_freqs, 0.0, sr / 2.0, n_mels, sr, None, "htk").contiguous())
        self.register_buffer("mean", mean[None, None, :].clone())
        self.register_buffer("std", std[None, None, :].clone())

    def forward(self, wav):                                   # wav: (B, samples)
        x = wav.unsqueeze(1)                                  # (B, 1, samples)
        x = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        y = F.conv1d(x, self.stft_w, stride=self.hop)         # (B, 402, T)
        re, im = y[:, :self.n_freqs], y[:, self.n_freqs:]
        power = re * re + im * im                             # (B, 201, T)
        mel = torch.matmul(power.transpose(1, 2), self.fb)    # (B, T, 80)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return (mel - self.mean) / (self.std + 1e-9)


class AudioToLogits(nn.Module):
    """raw audio (B, samples) -> (logits, features)."""

    def __init__(self, model, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.model = model
        self.feats = AudioFeatures(mean, std)

    def forward(self, wav):
        x = self.feats(wav)
        logits, _ = self.model(x)
        return logits, x


# ==============================================================================
# Helpers
# ==============================================================================
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def graph_signature(om):
    def dims(t):
        return [d.dim_param or d.dim_value for d in t.shape.dim]
    return {
        "inputs": [{"name": i.name, "dtype": "float32", "shape": dims(i.type.tensor_type)} for i in om.graph.input],
        "outputs": [{"name": o.name, "dtype": "float32", "shape": dims(o.type.tensor_type)} for o in om.graph.output],
    }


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
# 1. Export / quantize
# ==============================================================================
def export_features(pred: PhonePredictor, out_path: Path, sample_wav: np.ndarray) -> float:
    """features -> logits, dynamic time axis. Returns export seconds."""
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


def export_audio(pred: PhonePredictor, out_path: Path, sample_wav: np.ndarray) -> float:
    """raw audio -> (logits, features), dynamic samples axis. Returns export seconds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrap = AudioToLogits(pred.model, pred.feats.mean, pred.feats.std).eval()
    w0 = torch.from_numpy(np.ascontiguousarray(sample_wav, dtype=np.float32)).unsqueeze(0)
    t0 = time.time()
    torch.onnx.export(
        wrap, (w0,), str(out_path),
        opset_version=OPSET, dynamo=False,
        input_names=["audio"], output_names=["logits", "features"],
        dynamic_axes={"audio": {1: "samples"}, "logits": {1: "enc_time"}, "features": {1: "time"}},
        do_constant_folding=True,
    )
    return time.time() - t0


def quantize_int8(src_path: Path, dst_path: Path, nodes_to_exclude=None) -> float:
    """Dynamic int8 quantization of MatMul/Gemm weights (QInt8, per-channel)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    t0 = time.time()
    quantize_dynamic(
        str(src_path), str(dst_path),
        weight_type=QuantType.QInt8, per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=nodes_to_exclude,
        extra_options={"MatMulConstBOnly": True},
    )
    return time.time() - t0


# ==============================================================================
# 2. Verification on individual clips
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


def run_graph(sess, spec, wav, xn=None):
    """Run one clip through a session. Returns (logits (L,V), features_out or None)."""
    if spec["kind"] == "audio":
        outs = sess.run(["logits", "features"], {"audio": np.ascontiguousarray(wav, dtype=np.float32)[None, :]})
        return outs[0][0], outs[1][0]
    outs = sess.run(["logits"], {"features": xn})
    return outs[0][0], None


def verify_clip(pred: PhonePredictor, sess, spec: dict, row: dict) -> dict:
    wav = U.load_audio_16k(ROOT / row["wav"])
    xt = pred.feats(wav)                                      # (1, T, 80) torch reference
    with torch.inference_mode():
        t_logits, enc_lens = pred.model(xt)
    t_lg = t_logits[0, : int(enc_lens[0])].numpy()
    ref = pred.predict_array(wav)

    xn = None if spec["kind"] == "audio" else PO.logmel_cmvn(wav)
    o_lg, o_ft = run_graph(sess, spec, wav, xn)
    if spec["kind"] == "audio":
        feat_diff = (float(np.abs(xt.numpy()[0] - o_ft).max())
                     if xt.shape[1] == o_ft.shape[0] else float("inf"))
    else:
        feat_diff = float(np.abs(xt.numpy() - xn).max()) if xt.shape == xn.shape else float("inf")

    L = min(len(t_lg), len(o_lg))
    logit_diff = float(np.abs(t_lg[:L] - o_lg[:L]).max()) if t_lg.shape == o_lg.shape else float("inf")
    cos = cosine(t_lg[:L], o_lg[:L])

    dec = PO.decode_logits(o_lg)
    valid, _ = PO.validate_phone(dec["digits"])
    got_tc = [round(c, 3) for c in dec["confs"]]
    same = (bool(valid) == ref["valid"] and dec["digits"] == ref["raw_digits"]
            and " ".join(dec["tokens"]) == ref["raw_syllables"]
            and len(got_tc) == ref["n_tokens"])
    tc_diff = max((abs(a - b) for a, b in zip(got_tc, ref["token_confidences"])), default=0.0)
    conf_diff = abs(dec["conf"] - ref["confidence"])
    if spec["int8"]:
        # quantization shifts logits/confidences; decoded digits/syllables/validity must match
        ok = bool(same and feat_diff <= spec["tol_feat"])
    else:
        ok = bool(same and feat_diff <= spec["tol_feat"] and logit_diff <= TOL_LOGIT_MAX
                  and cos >= TOL_LOGIT_COS and tc_diff <= TOL_TOKEN_CONF and conf_diff <= TOL_CONF)
    return {
        "id": row["id"], "engine": row["engine"], "voice": row["voice"], "wav": row["wav"],
        "ground_truth": row["phone"],
        "torch_digits": ref["raw_digits"], "onnx_digits": dec["digits"],
        "valid": bool(valid), "phone": dec["digits"] if valid else None,
        "correct": bool(valid and dec["digits"] == row["phone"]),
        "confidence_torch": ref["confidence"], "confidence_onnx": round(dec["conf"], 4),
        "n_tokens": len(dec["tokens"]), "enc_frames": int(o_lg.shape[0]),
        "feature_max_abs_diff": feat_diff, "logits_max_abs_diff": logit_diff, "logits_cosine": cos,
        "token_conf_max_abs_diff": round(tc_diff, 6), "confidence_abs_diff": round(conf_diff, 6),
        "identical": bool(same), "pass": ok,
    }


# ==============================================================================
# 3. Full validation split through each ONNX file
# ==============================================================================
def evaluate_split(specs, sessions, val_rows):
    """Run every spec over the whole val split; reference = fp32 features model."""
    wavs = {r["id"]: PO.load_audio_16k(ROOT / r["wav"]) for r in val_rows}
    feats = {r["id"]: PO.logmel_cmvn(wavs[r["id"]]) for r in val_rows}
    ref_spec = next((s for s in specs if s["key"] == "fp32_features"), specs[0])
    out = {}
    ref = None
    for spec in [ref_spec] + [s for s in specs if s is not ref_spec]:
        sess = sessions[spec["key"]]
        rows_out = {}
        t_run = 0.0
        for r in val_rows:
            t0 = time.perf_counter()
            o_lg, _ = run_graph(sess, spec, wavs[r["id"]], feats[r["id"]])
            t_run += time.perf_counter() - t0
            dec = PO.decode_logits(o_lg)
            rows_out[r["id"]] = (dec["digits"], tuple(dec["tokens"]), dec["conf"])
        if spec is ref_spec:
            ref = rows_out
        n = len(val_rows)
        exact = sum(1 for r in val_rows if PO.validate_phone(rows_out[r["id"]][0])[0] and rows_out[r["id"]][0] == r["phone"])
        valid = sum(1 for r in val_rows if PO.validate_phone(rows_out[r["id"]][0])[0])
        same_d = sum(rows_out[r["id"]][0] == ref[r["id"]][0] for r in val_rows)
        same_t = sum(rows_out[r["id"]][1] == ref[r["id"]][1] for r in val_rows)
        max_cd = max(abs(rows_out[r["id"]][2] - ref[r["id"]][2]) for r in val_rows)
        out[spec["key"]] = {
            "n": n,
            "exact_match": round(exact / n, 6), "n_exact": exact,
            "valid": round(valid / n, 6), "n_valid": valid,
            "same_digits_as_fp32_features": round(same_d / n, 6), "n_same_digits": same_d,
            "same_tokens_as_fp32_features": round(same_t / n, 6), "n_same_tokens": same_t,
            "max_abs_conf_diff_vs_fp32": round(max_cd, 6),
            "inference_ms_per_clip": round(t_run / n * 1000, 2),
        }
        print(f"  [full val] {spec['key']:<14} exact {exact}/{n} = {exact / n * 100:.2f}% | valid {valid}/{n} | "
              f"same digits as fp32-features {same_d}/{n} | same tokens {same_t}/{n} | "
              f"max |dConf| {max_cd:.4f} | {t_run / n * 1000:.1f} ms/clip (inference only)", flush=True)
    return out


# ==============================================================================
# Main
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Export v3 checkpoint to ONNX (fp32 + int8, features + raw-audio) and verify vs PyTorch")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="PyTorch checkpoint (default checkpoints/best.pt)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="fp32 features-input model")
    ap.add_argument("--out-audio", default=str(DEFAULT_OUT_AUDIO), help="fp32 raw-audio-input model")
    ap.add_argument("--out-int8", default=str(DEFAULT_OUT_INT8), help="int8 features-input model")
    ap.add_argument("--out-audio-int8", default=str(DEFAULT_OUT_AUDIO_INT8), help="int8 raw-audio-input model")
    ap.add_argument("--no-int8", action="store_true", help="skip the int8 builds")
    ap.add_argument("--n-verify", type=int, default=10, help="number of validation clips to verify")
    ap.add_argument("--full-val", action="store_true", help="also evaluate every model on the full held-out val split")
    ap.add_argument("--skip-export", action="store_true", help="reuse existing .onnx files and only verify")
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort

    ckpt = Path(args.ckpt)
    out_fp32, out_audio = Path(args.out), Path(args.out_audio)
    out_int8, out_audio_int8 = Path(args.out_int8), Path(args.out_audio_int8)

    print(f"[1/6] loading checkpoint {ckpt.name} (CPU) ...", flush=True)
    pred = PhonePredictor(ckpt, device="cpu")

    rows = T.load_rows()
    clips, n_val = pick_verify_clips(rows, args.n_verify)
    _, val_ids = T.stratified_split(rows, val_frac=0.1, seed=42)
    val_rows = [r for r in rows if r["id"] in set(val_ids)]
    print(f"      dataset {len(rows)} clips | val split {n_val} clips | verifying {len(clips)}", flush=True)

    print("[2/6] checking standalone runtime constants vs phone_rules.py / base_model ...", flush=True)
    const_checks = check_embedded_constants()
    for k, v in const_checks.items():
        print(f"      {k}: {'OK' if v else 'MISMATCH'}")
    const_ok = all(const_checks.values())

    timings = {}
    if not args.skip_export:
        sample_wav = U.load_audio_16k(ROOT / clips[0]["wav"])
        print(f"[3/6] exporting ONNX (opset {OPSET}, dynamic time axis) ...", flush=True)
        timings["export_features_s"] = round(export_features(pred, out_fp32, sample_wav), 2)
        print(f"      features graph : {out_fp32.name} ({out_fp32.stat().st_size / 1e6:.1f} MB, {timings['export_features_s']}s)")
        timings["export_audio_s"] = round(export_audio(pred, out_audio, sample_wav), 2)
        print(f"      audio graph    : {out_audio.name} ({out_audio.stat().st_size / 1e6:.1f} MB, {timings['export_audio_s']}s)")
        if not args.no_int8:
            print("      quantizing int8 (dynamic QInt8, per-channel, MatMul/Gemm only) ...", flush=True)
            timings["quantize_features_s"] = round(quantize_int8(out_fp32, out_int8), 2)
            print(f"      features int8  : {out_int8.name} ({out_int8.stat().st_size / 1e6:.1f} MB, {timings['quantize_features_s']}s)")
            timings["quantize_audio_s"] = round(quantize_int8(out_audio, out_audio_int8, nodes_to_exclude=[MEL_MATMUL_NODE]), 2)
            print(f"      audio int8     : {out_audio_int8.name} ({out_audio_int8.stat().st_size / 1e6:.1f} MB, {timings['quantize_audio_s']}s)")
    else:
        print("[3/6] skipping export/quantization, reusing existing files", flush=True)

    specs = [
        {"key": "fp32_features", "variant": "fp32-features", "path": out_fp32, "kind": "features", "int8": False,
         "tol_feat": TOL_FEATURE_MAX, "quant": None, "exclude": []},
        {"key": "fp32_audio", "variant": "fp32-audio", "path": out_audio, "kind": "audio", "int8": False,
         "tol_feat": TOL_FEATURE_AUDIO_MAX, "quant": None, "exclude": []},
    ]
    if not args.no_int8:
        q = {"scheme": "dynamic int8, QInt8 weights, per-channel", "ops": "MatMul,Gemm",
             "tool": "onnxruntime.quantization.quantize_dynamic", "kept_fp32": "STFT Conv + mel MatMul"}
        specs += [
            {"key": "int8_features", "variant": "int8-features", "path": out_int8, "kind": "features", "int8": True,
             "tol_feat": TOL_FEATURE_MAX, "quant": q, "exclude": []},
            {"key": "int8_audio", "variant": "int8-audio", "path": out_audio_int8, "kind": "audio", "int8": True,
             "tol_feat": TOL_FEATURE_AUDIO_MAX, "quant": q, "exclude": [MEL_MATMUL_NODE]},
        ]
    for s in specs:
        if not s["path"].exists():
            raise SystemExit(f"missing ONNX file: {s['path']} (run without --skip-export)")

    print("[4/6] validating graphs with onnx.checker ...", flush=True)
    sessions, models = {}, {}
    for s in specs:
        om = onnx.load(str(s["path"]))
        onnx.checker.check_model(om)
        models[s["key"]], sessions[s["key"]] = om, ort.InferenceSession(str(s["path"]), providers=["CPUExecutionProvider"])
        sig = graph_signature(om)
        s["sig"] = sig
        print(f"      {s['key']:<14} opset {[o.version for o in om.opset_import]} ir {om.ir_version} | "
              f"in {[(i['name'], i['shape']) for i in sig['inputs']]} out {[(o['name'], o['shape']) for o in sig['outputs']]}")

    print(f"[5/6] verifying {len(clips)} validation clips per model: ONNX (+ numpy features) vs PyTorch ...", flush=True)
    verif = {}
    all_ok = const_ok
    for s in specs:
        results = [verify_clip(pred, sessions[s["key"]], s, row) for row in clips]
        n_ident = sum(r["identical"] for r in results)
        n_pass = sum(r["pass"] for r in results)
        ok = n_pass == len(clips)
        all_ok = all_ok and ok
        verif[s["key"]] = {"results": results, "n_identical": n_ident, "n_pass": n_pass, "ok": ok}
        for r in results:
            print(f"      [{s['key']:<13}] {r['id']:<15} gt={r['ground_truth']} torch={r['torch_digits']} onnx={r['onnx_digits']} "
                  f"dFeat={r['feature_max_abs_diff']:.1e} dLogit={r['logits_max_abs_diff']:.4f} "
                  f"dConf={r['confidence_abs_diff']:.1e} -> {'PASS' if r['pass'] else 'FAIL'}", flush=True)
        print(f"      [{s['key']:<13}] identical {n_ident}/{len(clips)} | pass {n_pass}/{len(clips)}", flush=True)

    full = None
    if args.full_val:
        print(f"[6/6] full validation split ({len(val_rows)} clips) through every ONNX file ...", flush=True)
        full = evaluate_split(specs, sessions, val_rows)

    # ---------------- metadata + sidecars ----------------
    metrics = pred.meta.get("metrics") or {}
    val_exact = metrics.get("val_exact", metrics.get("exact_match"))
    env = {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}
    for s in specs:
        om = models[s["key"]]
        v = verif[s["key"]]
        results = v["results"]
        meta_path = s["path"].with_suffix(".meta.json")
        full_val = full.get(s["key"]) if full else None
        if full_val is None and meta_path.exists():
            # --skip-export without --full-val: keep the full-split numbers from the previous run
            try:
                full_val = json.loads(meta_path.read_text(encoding="utf-8")).get("full_val")
            except Exception:  # noqa: BLE001
                full_val = None
        feat_notes = {
            "features": "CMVN-normalized log-mel features computed by the caller (predict_onnx.py has a numpy reference)",
            "audio": "raw 16 kHz mono float32 waveform in [-1, 1], min 4800 samples (0.3 s); log-mel + CMVN computed inside the graph",
        }
        meta = {
            "project": "myanmar-phone-number-asr",
            "onnx_file": s["path"].name,
            "variant": s["variant"],
            "sha256": None,   # filled after metadata embedding
            "size_bytes": None,
            "opset": OPSET,
            "ir_version": om.ir_version,
            "exporter": "torch.onnx.export (legacy TorchScript exporter, dynamo=False)",
            "quantization": s["quant"],
            "graph": s["sig"],
            "input_note": feat_notes[s["kind"]],
            "outputs_note": {"logits": "raw CTC logits; enc_time = ceil(time / 4) (Conformer subsampling)",
                             "features": "only in audio variant: the CMVN-normalized log-mel fed to the Conformer"},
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
            "environment": env,
            "constants_check": const_checks,
            "verification": {
                "split": "train.stratified_split(rows, val_frac=0.1, seed=42) -> val ids (held-out)",
                "n_clips": len(clips), "n_identical_predictions": v["n_identical"], "n_pass": v["n_pass"],
                "all_identical": v["n_identical"] == len(clips), "all_pass": v["ok"],
                "tolerance": None if s["int8"] else {
                    "feature_max_abs_diff": s["tol_feat"], "logits_max_abs_diff": TOL_LOGIT_MAX,
                    "logits_cosine_min": TOL_LOGIT_COS, "token_conf_max_abs_diff": TOL_TOKEN_CONF,
                    "confidence_abs_diff": TOL_CONF},
                "int8_criteria": ("decoded phone/syllables/validity identical to PyTorch; features within tolerance; "
                                  "logits and confidences reported only") if s["int8"] else None,
                "max_feature_abs_diff": max(r["feature_max_abs_diff"] for r in results),
                "max_logits_abs_diff": max(r["logits_max_abs_diff"] for r in results),
                "min_logits_cosine": min(r["logits_cosine"] for r in results),
                "max_token_conf_abs_diff": max(r["token_conf_max_abs_diff"] for r in results),
                "max_confidence_abs_diff": max(r["confidence_abs_diff"] for r in results),
                "clips": results,
            },
            "full_val": full_val,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        add_metadata(s["path"], {
            "project": "myanmar-phone-number-asr",
            "source": "https://github.com/kowinhtike/myanmar-phone-number-asr",
            "base_model": "freococo/myanmar_asr",
            "license": "apache-2.0",
            "variant": s["variant"],
            "quantization": "dynamic int8 (QInt8 per-channel, MatMul/Gemm)" if s["int8"] else "none (fp32)",
            "checkpoint_epoch": pred.meta.get("epoch"),
            "val_exact_match": val_exact,
            "input": f"{s['sig']['inputs'][0]['name']} {s['sig']['inputs'][0]['shape']} float32",
            "output": "; ".join(f"{o['name']} {o['shape']}" for o in s["sig"]["outputs"]) + " float32",
            "allowed_token_ids": ",".join(str(i) for i in PO.ALLOWED_IDS),
            "feature_config": "sr=16000 n_fft=400 win=400 hop=160 n_mels=80 htk reflect hann power=2 log_eps=1e-5 cmvn",
        })
        meta["sha256"] = sha256_of(s["path"])
        meta["size_bytes"] = s["path"].stat().st_size
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        s["meta"] = meta
        s["meta_path"] = meta_path

    print("-" * 100)
    print(f"{'variant':<14} {'size':>8} {'10-clip identical':>18} {'dFeat':>9} {'dLogit':>9} {'min cos':>9}  full-val")
    for s in specs:
        v = verif[s["key"]]
        m = s["meta"]
        fv = m["full_val"]
        fvs = f"{fv['exact_match'] * 100:.2f}% ({fv['n_exact']}/{fv['n']}) same-digits {fv['n_same_digits']}/{fv['n']}" if fv else "-"
        print(f"{s['variant']:<14} {m['size_bytes'] / 1e6:>6.1f}MB {v['n_identical']:>10}/{len(clips):<7} "
              f"{m['verification']['max_feature_abs_diff']:>9.2e} {m['verification']['max_logits_abs_diff']:>9.4f} "
              f"{m['verification']['min_logits_cosine']:>9.6f}  {fvs}")
    if not all_ok:
        print("VERIFICATION FAILED")
        sys.exit(1)
    print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()
