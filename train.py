#!/usr/bin/env python3
# ==============================================================================
# train.py — Phase 4
# Fine-tune freococo/myanmar_asr for continuous spoken Myanmar phone numbers.
#
#   - Freeze frontend + Conformer blocks 0-7 + attention decoder
#   - Train blocks 8-11 + enc_norm + ctc_fc (~6.8M / 23.75M params)
#   - CTC loss (blank=0), AdamW + warmup + cosine, light SpecAugment
#   - Model selection by Exact Phone Match Accuracy (constrained CTC decoding)
#
# Usage:
#   .venv/bin/python train.py --epochs 25
#   .venv/bin/python train.py --eval-only checkpoints/best.pt
# ==============================================================================
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch import optim

import asr_utils as U

BASE_MODEL_DIR = ROOT / "base_model"
META_PATH = ROOT / "data" / "tts_metadata.csv"
CACHE_PATH = ROOT / "data" / "features_tts.pt"
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

FREEZE_BLOCKS = 8          # blocks [0 .. FREEZE_BLOCKS-1] stay frozen
N_MELS = 80


# ==============================================================================
# Data
# ==============================================================================
def load_rows(meta_path=META_PATH):
    with open(meta_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_targets(rows, token2id):
    targets = {}
    for r in rows:
        toks = r["syllables"].split()
        try:
            targets[r["id"]] = [token2id[t] for t in toks]
        except KeyError as e:
            raise KeyError(f"{r['id']}: syllable {e} not in vocab.json")
    return targets


def stratified_split(rows, val_frac=0.1, seed=42):
    """Split by (engine, voice) so every voice/engine is represented in val."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["engine"], r["voice"])].append(r["id"])
    train_ids, val_ids = [], []
    for _, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * val_frac)))
        val_ids += ids[:n_val]
        train_ids += ids[n_val:]
    return sorted(train_ids), sorted(val_ids)


def build_feature_cache(rows, cache_path=CACHE_PATH, force=False):
    """Precompute (T, 80) log-mel+CMVN features for every clip (16 kHz mono)."""
    if cache_path.exists() and not force:
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        # cache may be a superset (e.g. when some engines are excluded from training)
        if all(r["id"] in cache for r in rows):
            print(f"feature cache loaded: {len(cache)} clips from {cache_path.name} "
                  f"(using {len(rows)})")
            return cache
    print(f"building feature cache for {len(rows)} clips ...", flush=True)
    feats = U.LogMelCMVN(BASE_MODEL_DIR / "cmvn.json")
    cache = {}
    t0 = time.time()
    for i, r in enumerate(rows):
        wav = U.load_audio_16k(ROOT / r["wav"])
        cache[r["id"]] = feats(wav).squeeze(0).contiguous()      # (T, 80)
        if (i + 1) % 500 == 0:
            print(f"  features {i + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(cache, cache_path)
    print(f"feature cache saved: {cache_path.name} ({cache_path.stat().st_size / 1e6:.0f} MB)")
    return cache


# ==============================================================================
# Batching / SpecAugment
# ==============================================================================
def make_batches(ids, cache, batch_size, rng=None):
    """Length-bucketed batches (jittered sort), batch order shuffled per epoch."""
    items = []
    for i in ids:
        L = int(cache[i].shape[0])
        items.append((L + (rng.uniform(0, 0.05 * L) if rng else 0.0), i))
    items.sort(key=lambda x: x[0])
    batches = [[i for _, i in items[k:k + batch_size]] for k in range(0, len(items), batch_size)]
    if rng:
        rng.shuffle(batches)
    return batches


def collate(batch_ids, cache, targets, device, specaug_rng=None):
    B = len(batch_ids)
    lens = torch.tensor([cache[i].shape[0] for i in batch_ids], dtype=torch.long)
    maxT = int(lens.max())
    x = torch.zeros(B, maxT, N_MELS, dtype=torch.float32)
    for b, i in enumerate(batch_ids):
        x[b, :cache[i].shape[0]] = cache[i]
    if specaug_rng is not None:
        x = spec_augment(x, lens, specaug_rng)
    tg = [targets[i] for i in batch_ids]
    target_lens = torch.tensor([len(t) for t in tg], dtype=torch.long)
    flat = torch.tensor([tok for t in tg for tok in t], dtype=torch.long)
    return x.to(device), lens, flat, target_lens


def spec_augment(x, lens, rng, n_freq=1, max_freq=8, n_time=1, max_time=25):
    """Light SpecAugment: zero (CMVN mean) frequency/time bands. x: (B, T, 80)."""
    B, T, F = x.shape
    for b in range(B):
        t_len = int(lens[b])
        for _ in range(n_freq):
            w = int(rng.integers(0, max_freq + 1))
            if w > 0:
                s = int(rng.integers(0, F - w + 1))
                x[b, :t_len, s:s + w] = 0.0
        for _ in range(n_time):
            w = int(rng.integers(0, min(max_time, max(1, t_len // 4)) + 1))
            if w > 0:
                s = int(rng.integers(0, t_len - w + 1))
                x[b, s:s + w, :] = 0.0
    return x


# ==============================================================================
# Model setup
# ==============================================================================
def build_trainable_model(device, freeze_blocks=FREEZE_BLOCKS):
    model = U.load_asr_model(BASE_MODEL_DIR, device=device)
    for p in model.parameters():
        p.requires_grad = False
    trainable_modules = [*model.blocks[freeze_blocks:], model.enc_norm, model.ctc_fc]
    for m in trainable_modules:
        for p in m.parameters():
            p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return model, n_train, n_total


# ==============================================================================
# Decoding / metrics
# ==============================================================================
def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.inference_mode()
def evaluate(model, ids, cache, targets, phone_of, syl_of, id2token, device,
             allowed_ids, batch_size=32, collect=False):
    """Constrained greedy CTC decode -> digit string -> exact phone match + SER."""
    model.eval()
    allowed = torch.tensor(allowed_ids, dtype=torch.long, device=device)
    exact, ser_num, ser_den = 0, 0, 0
    results = []
    for k in range(0, len(ids), batch_size):
        b = ids[k:k + batch_size]
        x, lens, _, _ = collate(b, cache, targets, device)
        logits, enc_lens = model(x, lens)
        masked = torch.full_like(logits, float("-inf"))
        masked[..., allowed] = logits[..., allowed]
        best = masked.argmax(dim=-1)                       # (B, T')
        for i, cid in enumerate(b):
            L = int(enc_lens[i])
            hyp_ids = best[i, :L].cpu().tolist()
            toks = U.greedy_ctc_decode(hyp_ids, id2token)
            digits, unknown = U.tokens_to_digits(toks)
            ok = digits == phone_of[cid]
            exact += int(ok)
            ser_num += levenshtein(toks, syl_of[cid])
            ser_den += len(syl_of[cid])
            if collect:
                results.append({"id": cid, "ok": ok, "digits": digits,
                                "phone": phone_of[cid], "unknown": unknown,
                                "syllables": " ".join(toks)})
    model.train()
    out = {"exact_match": exact / max(1, len(ids)), "ser": ser_num / max(1, ser_den)}
    if collect:
        out["results"] = results
    return out


def breakdown(results, rows_by_id):
    """Per-engine / per-voice accuracy on val results."""
    out = {"engine": defaultdict(lambda: [0, 0]), "voice": defaultdict(lambda: [0, 0])}
    for r in results:
        row = rows_by_id[r["id"]]
        for key in ("engine", "voice"):
            v = row[key]
            out[key][v][0] += int(r["ok"])
            out[key][v][1] += 1
    return {k: {kk: {"acc": round(v[0] / v[1], 4), "n": v[1]} for kk, v in d.items()}
            for k, d in out.items()}


# Spoken-style patterns marked in the syllable transcript
PATTERN_MARKERS = {
    "repeat": ("လုံး", "ခါ"),        # ငါးနှစ်လုံး -> 55, ကိုးသုံးခါ -> 999
    "zero_as_wa": ("ဝ",),            # 0 spoken as "ဝ"
    "formal7": ("နစ်",),             # 7 spoken as "ခု နစ်"
    "place_suffix": ("ဆယ်", "ရာ", "ထောင်"),
}


def pattern_breakdown(results, rows_by_id):
    """Accuracy on val clips containing each spoken-style pattern (a clip may match several)."""
    out = {}
    for name, markers in PATTERN_MARKERS.items():
        ids = [r for r in results
               if any(m in rows_by_id[r["id"]]["syllables"].split() for m in markers)]
        if ids:
            ok = sum(int(r["ok"]) for r in ids)
            out[name] = {"acc": round(ok / len(ids), 4), "n": len(ids)}
    return out


# ==============================================================================
# Train / eval
# ==============================================================================
def compute_loss(model, batch, ctc):
    x, lens, flat, target_lens = batch
    logits, enc_lens = model(x, lens)
    log_probs = logits.float().log_softmax(dim=-1)
    # CTCLoss on CPU (MPS-safe); gradient flows back to MPS tensors
    loss = ctc(log_probs.transpose(0, 1).cpu(), flat.cpu(), enc_lens.cpu(), target_lens.cpu())
    return loss


def parse_args():
    ap = argparse.ArgumentParser(description="Phase 4 — fine-tune Conformer ASR for phone numbers")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--specaug", dest="specaug", action="store_true", default=True)
    ap.add_argument("--no-specaug", dest="specaug", action="store_false")
    ap.add_argument("--freeze-blocks", type=int, default=FREEZE_BLOCKS)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--exclude-engines", nargs="*", default=[],
                    help="TTS engines to drop from training+val, e.g. --exclude-engines gtts")
    ap.add_argument("--eval-only", default=None, help="checkpoint path to evaluate")
    ap.add_argument("--cache", default=str(CACHE_PATH))
    ap.add_argument("--out-dir", default=str(CKPT_DIR))
    ap.add_argument("--log-csv", default=str(LOG_DIR / "train_log.csv"))
    return ap.parse_args()


def main():
    args = parse_args()
    device = U.pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 78)
    print(f"Phase 4 — train.py | device={device} | torch {torch.__version__}")
    print("=" * 78)

    rows = load_rows()
    exclude = {e.strip().lower() for item in args.exclude_engines for e in item.split(",") if e.strip()}
    if exclude:
        before = len(rows)
        rows = [r for r in rows if r["engine"].strip().lower() not in exclude]
        print(f"excluded engines {sorted(exclude)}: {before} -> {len(rows)} clips")
        if not rows:
            raise SystemExit("no clips left after --exclude-engines")
    rows_by_id = {r["id"]: r for r in rows}
    token2id, id2token = U.load_vocab(BASE_MODEL_DIR / "vocab.json")
    allowed_ids = U.allowed_ctc_token_ids(token2id)
    targets = build_targets(rows, token2id)
    phone_of = {r["id"]: r["phone"] for r in rows}
    syl_of = {r["id"]: r["syllables"].split() for r in rows}
    train_ids, val_ids = stratified_split(rows, args.val_frac, args.seed)
    print(f"dataset: {len(rows)} clips | train {len(train_ids)} | val {len(val_ids)}")
    print(f"allowed CTC ids ({len(allowed_ids)}): {allowed_ids}")

    cache = build_feature_cache(rows, Path(args.cache))
    ckpt_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    model, n_train, n_total = build_trainable_model(device, args.freeze_blocks)
    print(f"trainable params: {n_train:,} / {n_total:,} ({n_train / n_total * 100:.1f}%) "
          f"| frozen blocks 0-{args.freeze_blocks - 1} + frontend + decoder")

    # ---------------- eval-only ----------------
    if args.eval_only:
        ckpt = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.to(device)
        m = evaluate(model, val_ids, cache, targets, phone_of, syl_of, id2token, device,
                     allowed_ids, collect=True)
        bd = breakdown(m["results"], rows_by_id)
        pd = pattern_breakdown(m["results"], rows_by_id)
        print(f"val exact_match: {m['exact_match'] * 100:.2f}% | val SER: {m['ser'] * 100:.2f}%")
        print("by engine:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in bd["engine"].items()})
        print("by voice :", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in bd["voice"].items()})
        print("by pattern:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in pd.items()})
        return

    # ---------------- zero-shot baseline ----------------
    baseline = None
    if not args.skip_baseline:
        t0 = time.time()
        baseline = evaluate(model, val_ids, cache, targets, phone_of, syl_of, id2token,
                            device, allowed_ids)
        print(f"[baseline zero-shot] val exact_match: {baseline['exact_match'] * 100:.2f}% | "
              f"val SER: {baseline['ser'] * 100:.2f}% | {time.time() - t0:.1f}s", flush=True)

    # ---------------- optimizer / scheduler ----------------
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / max(1, args.warmup_steps)
        prog = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ctc = nn.CTCLoss(blank=U.BLANK_ID, zero_infinity=True, reduction="mean")

    log_fields = ["epoch", "train_loss", "val_exact", "val_ser", "lr", "epoch_time_s"]
    log_exists = log_csv.exists() and log_csv.stat().st_size > 0
    logf = open(log_csv, "a", newline="", encoding="utf-8")
    logw = csv.DictWriter(logf, fieldnames=log_fields)
    if not log_exists:
        logw.writeheader()
        logf.flush()

    best = {"exact": -1.0, "ser": 1.0, "epoch": 0}
    t_all = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch)
        batches = make_batches(train_ids, cache, args.batch_size, rng)
        t0 = time.time()
        loss_sum, n_steps = 0.0, 0
        for step, b in enumerate(batches):
            sa = (np.random.default_rng(args.seed * 100000 + epoch * 1000 + step)
                  if args.specaug else None)
            batch = collate(b, cache, targets, device, specaug_rng=sa)
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model, batch, ctc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_steps += 1
            if (step + 1) % 50 == 0:
                print(f"  ep {epoch:02d} step {step + 1}/{len(batches)} "
                      f"loss {loss_sum / n_steps:.3f} ({(time.time() - t0):.0f}s)", flush=True)
        train_loss = loss_sum / max(1, n_steps)
        ep_time = time.time() - t0

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if do_eval:
            val = evaluate(model, val_ids, cache, targets, phone_of, syl_of, id2token,
                           device, allowed_ids)
            val_exact, val_ser = val["exact_match"], val["ser"]
        else:
            val_exact, val_ser = float("nan"), float("nan")

        cur_lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch:02d}/{args.epochs} | loss {train_loss:.4f} | "
              f"val exact {val_exact * 100:5.2f}% | val SER {val_ser * 100:5.2f}% | "
              f"lr {cur_lr:.2e} | {ep_time:.0f}s", flush=True)

        logw.writerow({"epoch": epoch, "train_loss": f"{train_loss:.5f}",
                       "val_exact": f"{val_exact:.5f}", "val_ser": f"{val_ser:.5f}",
                       "lr": f"{cur_lr:.3e}", "epoch_time_s": f"{ep_time:.1f}"})
        logf.flush()
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "val_exact": None if math.isnan(val_exact) else round(val_exact, 5),
                        "val_ser": None if math.isnan(val_ser) else round(val_ser, 5),
                        "lr": cur_lr, "epoch_time_s": round(ep_time, 1)})

        if do_eval and (val_exact > best["exact"] or
                        (val_exact == best["exact"] and val_ser < best["ser"])):
            best = {"exact": val_exact, "ser": val_ser, "epoch": epoch}
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "metrics": {"val_exact": val_exact, "val_ser": val_ser},
                        "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))}},
                       ckpt_dir / "best.pt")
            print(f"  -> new best saved (epoch {epoch}: exact {val_exact * 100:.2f}%, "
                  f"SER {val_ser * 100:.2f}%)", flush=True)

    logf.close()
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": args.epochs, "args": {k: v for k, v in vars(args).items()
                                               if isinstance(v, (int, float, str, bool))}},
               ckpt_dir / "last.pt")

    # ---------------- final eval on best checkpoint ----------------
    print("\nEvaluating best checkpoint ...", flush=True)
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.to(device)
    m = evaluate(model, val_ids, cache, targets, phone_of, syl_of, id2token, device,
                 allowed_ids, collect=True)
    bd = breakdown(m["results"], rows_by_id)
    pd = pattern_breakdown(m["results"], rows_by_id)
    print(f"BEST epoch {best_ckpt['epoch']} | val exact {m['exact_match'] * 100:.2f}% | "
          f"val SER {m['ser'] * 100:.2f}%")
    print("by engine:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in bd["engine"].items()})
    print("by voice :", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in bd["voice"].items()})
    print("by pattern:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in pd.items()})
    for r in m["results"][:5]:
        if not r["ok"]:
            print(f"  miss {r['id']}: pred {r['digits']} vs ref {r['phone']} | {r['syllables']}")

    report = {
        "device": device, "torch": torch.__version__,
        "n_total_params": n_total, "n_trainable_params": n_train,
        "freeze_blocks": args.freeze_blocks,
        "dataset": {"total": len(rows), "train": len(train_ids), "val": len(val_ids)},
        "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                        "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps,
                        "grad_clip": args.grad_clip, "specaug": args.specaug, "seed": args.seed},
        "baseline_zero_shot": baseline,
        "best_epoch": best_ckpt["epoch"],
        "best_val": {"exact_match": m["exact_match"], "ser": m["ser"]},
        "breakdown": bd,
        "patterns": pd,
        "total_train_time_min": round((time.time() - t_all) / 60, 2),
        "history": history,
        "checkpoint": str((ckpt_dir / "best.pt").relative_to(ROOT)),
    }
    (ROOT / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"\nreport -> train_report.json | checkpoint -> {report['checkpoint']}")
    print(f"total time: {report['total_train_time_min']} min")


if __name__ == "__main__":
    main()
