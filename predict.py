#!/usr/bin/env python3
# ==============================================================================
# predict.py — Phase 5
# Inference + Myanmar phone-number validator for the fine-tuned digit ASR.
#
#   audio file -> 16 kHz mono -> log-mel+CMVN -> ConformerASR ->
#   constrained CTC greedy decode (blank + digit syllables only) ->
#   syllable tokens -> digits -> phone-number validation -> JSON
#
# Usage:
#   .venv/bin/python predict.py clip.wav
#   .venv/bin/python predict.py clip1.wav clip2.mp3 --json
# ==============================================================================
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import asr_utils as U

DEFAULT_CKPT = ROOT / "checkpoints" / "best.pt"
PHONE_RE = re.compile(r"^09\d{7,9}$")     # 09 + 7..9 digits => 9..11 digits total


# ==============================================================================
# Phone-number validator
# ==============================================================================
def validate_phone(digits: str) -> tuple:
    """Validate a Myanmar mobile number (09xxxxxxxxx, 9-11 digits). Returns (valid, reason)."""
    if not digits:
        return False, "no_digits"
    if not digits.isdigit():
        return False, "non_digit"
    if not digits.startswith("09"):
        return False, "missing_09_prefix"
    if len(digits) < 9:
        return False, "too_short"
    if len(digits) > 11:
        return False, "too_long"
    if not PHONE_RE.match(digits):
        return False, "bad_format"
    return True, "ok"


# ==============================================================================
# Predictor (load model once, reuse for CLI / web)
# ==============================================================================
class PhonePredictor:
    def __init__(self, ckpt=DEFAULT_CKPT, device="auto", lead_pad=0.0):
        ckpt = Path(ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        self.ckpt = ckpt
        self.device = U.pick_device(device)
        self.lead_pad = float(lead_pad)
        self.token2id, self.id2token = U.load_vocab()
        self.allowed_ids = U.allowed_ctc_token_ids(self.token2id)
        self.feats = U.LogMelCMVN()
        self.model = U.load_asr_model(device=self.device)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device)
        self.model.eval()
        self.meta = {"epoch": state.get("epoch"), "metrics": state.get("metrics")}

    @torch.inference_mode()
    def predict_array(self, wav: np.ndarray) -> dict:
        """wav: 16 kHz mono float32 np.ndarray."""
        t0 = time.perf_counter()
        if self.lead_pad > 0:
            wav = np.concatenate([np.zeros(int(self.lead_pad * U.SAMPLE_RATE), np.float32), wav])
        duration_s = len(wav) / U.SAMPLE_RATE
        if len(wav) < int(0.3 * U.SAMPLE_RATE):
            return self._result("", [], [], 0.0, 0.0, duration_s, t0, "audio_too_short")

        x = self.feats(wav).to(self.device)
        logits, enc_lens = self.model(x)
        L = int(enc_lens[0])
        lg = logits[0, :L]
        allowed = torch.tensor(self.allowed_ids, dtype=torch.long, device=self.device)
        masked = torch.full_like(lg, float("-inf"))
        masked[:, allowed] = lg[:, allowed]
        probs = masked.softmax(dim=-1)
        top_p, top_id = probs.max(dim=-1)
        ids = top_id.cpu().tolist()
        ps = top_p.cpu().tolist()

        tokens, confs, prev = [], [], -1
        for i, p in zip(ids, ps):
            if i != prev and i != U.BLANK_ID:
                t = self.id2token.get(i)
                if t:
                    tokens.append(t)
                    confs.append(float(p))
            prev = i

        digits, unknown = U.tokens_to_digits(tokens)
        conf = float(np.mean(confs)) if confs else 0.0
        return self._result(digits, tokens, unknown, conf, confs, duration_s, t0, "ok")

    def _result(self, digits, tokens, unknown, conf, confs, duration_s, t0, status):
        valid, reason = validate_phone(digits)
        return {
            "valid": bool(valid),
            "phone": digits if valid else None,
            "raw_digits": digits,
            "raw_syllables": " ".join(tokens),
            "unknown_tokens": unknown,
            "confidence": round(conf, 4),
            "token_confidences": [round(c, 3) for c in confs],
            "n_tokens": len(tokens),
            "duration_s": round(duration_s, 2),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "reason": reason,
            "status": status,
        }

    def predict_file(self, path) -> dict:
        wav = U.load_audio_16k(path)
        return self.predict_array(wav)


# ==============================================================================
# CLI
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Phase 5 — predict phone number from audio")
    ap.add_argument("inputs", nargs="*", help="audio file(s): wav/mp3/m4a/webm/flac ...")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--lead-pad", type=float, default=0.0, help="seconds of leading silence")
    ap.add_argument("--json", action="store_true", help="compact JSON output (one per line)")
    args = ap.parse_args()
    if not args.inputs:
        ap.error("no input audio given")

    pred = PhonePredictor(args.ckpt, args.device, args.lead_pad)
    for path in args.inputs:
        try:
            res = pred.predict_file(path)
        except Exception as e:  # noqa: BLE001
            res = {"valid": False, "phone": None, "error": f"{type(e).__name__}: {e}", "file": str(path)}
        res_out = {"file": str(path), **res}
        if args.json:
            print(json.dumps(res_out, ensure_ascii=False))
        else:
            print(json.dumps(res_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
