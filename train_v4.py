#!/usr/bin/env python3
# ==============================================================================
# train_v4.py — v4: v3 + real voice (oversampled) + place-value TTS augmentation
#
# Why v4:
#   - v3 (TTS-only) gets 93.3% exact on real voice (batch 1) but only 61.2% on
#     place-value readings (ဆယ်/ရာ/ထောင်) because the TTS dataset has 0
#     place-value clips and real-voice acoustic mismatch (mic/noise) exists.
#   - v4 continues from the v3 checkpoint and adds:
#       * real-voice clips: split=train (136 fit + 24 dev), oversampled x4
#       * place-value TTS clips (edge-tts, generate_tts_place.py) ~550
#       * real held-out test (40) is NEVER trained on and never used for
#         checkpoint selection -> honest real-voice accuracy
#
# Model selection: combined exact-match over TTS val (382) + place TTS val (~54)
# + real dev (24). Final report also covers real train + real held-out test.
#
# Usage:
#   .venv/bin/python train_v4.py --epochs 25 --lr 5e-5 --init-from checkpoints/best.pt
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

import train as T
import asr_utils as U

CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
PLACE_META = ROOT / "data" / "tts_place_metadata.csv"
REAL_META = ROOT / "data" / "real_metadata.csv"
CACHE_TTS = ROOT / "data" / "features_tts.pt"
CACHE_PLACE = ROOT / "data" / "features_tts_place.pt"
CACHE_REAL = ROOT / "data" / "features_real.pt"


def real_dev_split(rows, frac=0.15, seed=42):
    """Stratified-by-pattern dev split of real train rows -> (fit_ids, dev_ids)."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["pattern"]].append(r["id"])
    fit, dev = [], []
    for _, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = max(1, int(round(len(ids) * frac)))
        dev += ids[:n]
        fit += ids[n:]
    return sorted(fit), sorted(dev)


def eval_set(model, ids, cache, targets, phone_of, syl_of, id2token, device, allowed_ids,
             collect=False):
    return T.evaluate(model, ids, cache, targets, phone_of, syl_of, id2token, device,
                      allowed_ids, collect=collect)


def summarize_real(results, rows_by_id):
    """exact / valid / SER + per-pattern breakdown for real-voice results."""
    n = len(results)
    exact = sum(int(r["ok"]) for r in results)
    valid = sum(int(U.validate_phone(r["digits"])[0]) for r in results)
    ser_num = sum(T.levenshtein(r["syllables"].split(), rows_by_id[r["id"]]["syllables"].split())
                  for r in results)
    ser_den = sum(len(rows_by_id[r["id"]]["syllables"].split()) for r in results)
    pat = defaultdict(lambda: [0, 0])
    for r in results:
        p = rows_by_id[r["id"]]["pattern"]
        pat[p][0] += int(r["ok"])
        pat[p][1] += 1
    return {
        "n": n,
        "exact": round(exact / max(1, n), 4),
        "valid": round(valid / max(1, n), 4),
        "ser": round(ser_num / max(1, ser_den), 4),
        "by_pattern": {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(pat.items())},
    }


def parse_args():
    ap = argparse.ArgumentParser(description="v4 — v3 + real voice + place-value TTS")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--specaug", dest="specaug", action="store_true", default=True)
    ap.add_argument("--no-specaug", dest="specaug", action="store_false")
    ap.add_argument("--freeze-blocks", type=int, default=T.FREEZE_BLOCKS)
    ap.add_argument("--init-from", default=str(CKPT_DIR / "best.pt"),
                    help="checkpoint to start from (v3 best.pt)")
    ap.add_argument("--real-oversample", type=int, default=4,
                    help="repeat each real train clip this many times per epoch")
    ap.add_argument("--real-dev-frac", type=float, default=0.15)
    ap.add_argument("--place-val-frac", type=float, default=0.1)
    ap.add_argument("--out-best", default=str(CKPT_DIR / "best_v4.pt"))
    ap.add_argument("--out-last", default=str(CKPT_DIR / "last_v4.pt"))
    ap.add_argument("--log-csv", default=str(LOG_DIR / "train_log_v4.csv"))
    ap.add_argument("--report", default=str(ROOT / "train_v4_report.json"))
    return ap.parse_args()


def main():
    args = parse_args()
    device = U.pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 78)
    print(f"v4 — train_v4.py | device={device} | torch {torch.__version__}")
    print("=" * 78)

    # ---------------- data ----------------
    tts_rows = T.load_rows(T.META_PATH)
    place_rows = T.load_rows(PLACE_META)
    real_all = T.load_rows(REAL_META)
    real_train_rows = [r for r in real_all if r["split"] == "train"]
    real_test_rows = [r for r in real_all if r["split"] == "test"]
    real_fit_ids, real_dev_ids = real_dev_split(real_train_rows, args.real_dev_frac, args.seed)
    real_test_ids = sorted(r["id"] for r in real_test_rows)
    real_train_ids = sorted(r["id"] for r in real_train_rows)

    all_rows = tts_rows + place_rows + real_all
    rows_by_id = {r["id"]: r for r in all_rows}
    token2id, id2token = U.load_vocab(T.BASE_MODEL_DIR / "vocab.json")
    allowed_ids = U.allowed_ctc_token_ids(token2id)
    targets = T.build_targets(all_rows, token2id)
    phone_of = {r["id"]: r["phone"] for r in all_rows}
    syl_of = {r["id"]: r["syllables"].split() for r in all_rows}

    tts_train_ids, tts_val_ids = T.stratified_split(tts_rows, 0.1, args.seed)
    place_train_ids, place_val_ids = T.stratified_split(place_rows, args.place_val_frac, args.seed)

    real_fit_os = [i for _ in range(args.real_oversample) for i in real_fit_ids]
    train_ids = tts_train_ids + place_train_ids + real_fit_os
    print(f"TTS base   : {len(tts_rows)} | train {len(tts_train_ids)} | val {len(tts_val_ids)}")
    print(f"TTS place  : {len(place_rows)} | train {len(place_train_ids)} | val {len(place_val_ids)}")
    print(f"Real voice : {len(real_all)} | fit {len(real_fit_ids)} x{args.real_oversample} = {len(real_fit_os)}"
          f" | dev {len(real_dev_ids)} | held-out test {len(real_test_ids)}")
    print(f"train samples/epoch: {len(train_ids)}")
    print(f"allowed CTC ids ({len(allowed_ids)}): {allowed_ids}")

    # ---------------- features ----------------
    cache = {}
    cache.update(T.build_feature_cache(tts_rows, Path(CACHE_TTS)))
    cache.update(T.build_feature_cache(place_rows, Path(CACHE_PLACE)))
    cache.update(T.build_feature_cache(real_all, Path(CACHE_REAL)))
    print(f"feature cache: {len(cache)} clips")

    # ---------------- model ----------------
    model, n_train, n_total = T.build_trainable_model(device, args.freeze_blocks)
    if args.init_from and Path(args.init_from).exists():
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"init from {Path(args.init_from).name}: epoch {ckpt.get('epoch')} | "
              f"metrics {ckpt.get('metrics')}")
    model.to(device)
    print(f"trainable params: {n_train:,} / {n_total:,} ({n_train / n_total * 100:.1f}%)")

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

    log_csv = Path(args.log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    log_fields = ["epoch", "train_loss", "tts_val_exact", "place_val_exact", "real_dev_exact",
                  "combined_exact", "lr", "epoch_time_s"]
    logf = open(log_csv, "w", newline="", encoding="utf-8")
    logw = csv.DictWriter(logf, fieldnames=log_fields)
    logw.writeheader()

    def combined_score(tts_m, place_m, dev_m):
        ok = (tts_m["exact_match"] * len(tts_val_ids) + place_m["exact_match"] * len(place_val_ids)
              + dev_m["exact_match"] * len(real_dev_ids))
        return ok / max(1, len(tts_val_ids) + len(place_val_ids) + len(real_dev_ids))

    best = {"combined": -1.0, "epoch": 0}
    history = []
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch)
        batches = T.make_batches(train_ids, cache, args.batch_size, rng)
        t0 = time.time()
        loss_sum, n_steps = 0.0, 0
        for step, b in enumerate(batches):
            sa = (np.random.default_rng(args.seed * 100000 + epoch * 1000 + step)
                  if args.specaug else None)
            batch = T.collate(b, cache, targets, device, specaug_rng=sa)
            opt.zero_grad(set_to_none=True)
            loss = T.compute_loss(model, batch, ctc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_steps += 1
            if (step + 1) % 70 == 0:
                print(f"  ep {epoch:02d} step {step + 1}/{len(batches)} "
                      f"loss {loss_sum / n_steps:.3f} ({time.time() - t0:.0f}s)", flush=True)
        train_loss = loss_sum / max(1, n_steps)
        ep_time = time.time() - t0

        tts_m = eval_set(model, tts_val_ids, cache, targets, phone_of, syl_of, id2token,
                         device, allowed_ids)
        place_m = eval_set(model, place_val_ids, cache, targets, phone_of, syl_of, id2token,
                           device, allowed_ids)
        dev_m = eval_set(model, real_dev_ids, cache, targets, phone_of, syl_of, id2token,
                         device, allowed_ids)
        combined = combined_score(tts_m, place_m, dev_m)
        cur_lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch:02d}/{args.epochs} | loss {train_loss:.4f} | "
              f"tts_val {tts_m['exact_match'] * 100:5.2f}% | place_val {place_m['exact_match'] * 100:5.2f}% | "
              f"real_dev {dev_m['exact_match'] * 100:5.2f}% | combined {combined * 100:5.2f}% | "
              f"lr {cur_lr:.2e} | {ep_time:.0f}s", flush=True)

        logw.writerow({"epoch": epoch, "train_loss": f"{train_loss:.5f}",
                       "tts_val_exact": f"{tts_m['exact_match']:.5f}",
                       "place_val_exact": f"{place_m['exact_match']:.5f}",
                       "real_dev_exact": f"{dev_m['exact_match']:.5f}",
                       "combined_exact": f"{combined:.5f}",
                       "lr": f"{cur_lr:.3e}", "epoch_time_s": f"{ep_time:.1f}"})
        logf.flush()
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "tts_val_exact": round(tts_m["exact_match"], 5),
                        "place_val_exact": round(place_m["exact_match"], 5),
                        "real_dev_exact": round(dev_m["exact_match"], 5),
                        "combined_exact": round(combined, 5),
                        "lr": cur_lr, "epoch_time_s": round(ep_time, 1)})

        if combined > best["combined"]:
            best = {"combined": combined, "epoch": epoch}
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch,
                        "metrics": {"tts_val_exact": tts_m["exact_match"],
                                    "place_val_exact": place_m["exact_match"],
                                    "real_dev_exact": dev_m["exact_match"],
                                    "combined_exact": combined},
                        "args": {k: v for k, v in vars(args).items()
                                 if isinstance(v, (int, float, str, bool))}},
                       Path(args.out_best))
            print(f"  -> new best saved (epoch {epoch}: combined {combined * 100:.2f}%)", flush=True)

    logf.close()
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": args.epochs,
                "args": {k: v for k, v in vars(args).items()
                         if isinstance(v, (int, float, str, bool))}},
               Path(args.out_last))

    # ---------------- final evaluation on best checkpoint ----------------
    print("\nEvaluating best v4 checkpoint ...", flush=True)
    best_ckpt = torch.load(args.out_best, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.to(device)

    tts_val = eval_set(model, tts_val_ids, cache, targets, phone_of, syl_of, id2token,
                       device, allowed_ids, collect=True)
    place_val = eval_set(model, place_val_ids, cache, targets, phone_of, syl_of, id2token,
                         device, allowed_ids, collect=True)
    real_train = eval_set(model, real_train_ids, cache, targets, phone_of, syl_of, id2token,
                          device, allowed_ids, collect=True)
    real_test = eval_set(model, real_test_ids, cache, targets, phone_of, syl_of, id2token,
                         device, allowed_ids, collect=True)
    real_dev = eval_set(model, real_dev_ids, cache, targets, phone_of, syl_of, id2token,
                        device, allowed_ids, collect=True)

    bd = T.breakdown(tts_val["results"], rows_by_id)
    pd = T.pattern_breakdown(tts_val["results"], rows_by_id)
    rt = summarize_real(real_test["results"], rows_by_id)
    rtr = summarize_real(real_train["results"], rows_by_id)
    rdev = summarize_real(real_dev["results"], rows_by_id)

    print(f"BEST epoch {best_ckpt['epoch']} | combined {best_ckpt['metrics']['combined_exact'] * 100:.2f}%")
    print(f"TTS val  : exact {tts_val['exact_match'] * 100:.2f}% | SER {tts_val['ser'] * 100:.2f}% "
          f"(n={len(tts_val_ids)})")
    print("  by engine:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in bd["engine"].items()})
    print("  by pattern:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in pd.items()})
    print(f"TTS place val: exact {place_val['exact_match'] * 100:.2f}% | SER {place_val['ser'] * 100:.2f}% "
          f"(n={len(place_val_ids)})")
    print(f"REAL train   : exact {rtr['exact'] * 100:.2f}% | valid {rtr['valid'] * 100:.2f}% | "
          f"SER {rtr['ser'] * 100:.2f}% (n={rtr['n']})")
    print(f"REAL dev     : exact {rdev['exact'] * 100:.2f}% | valid {rdev['valid'] * 100:.2f}% | "
          f"SER {rdev['ser'] * 100:.2f}% (n={rdev['n']})")
    print(f"REAL test    : exact {rt['exact'] * 100:.2f}% | valid {rt['valid'] * 100:.2f}% | "
          f"SER {rt['ser'] * 100:.2f}% (n={rt['n']})")
    print("  test by pattern:", {k: f"{v['acc'] * 100:.1f}% (n={v['n']})" for k, v in rt["by_pattern"].items()})
    print("\nreal test misses:")
    for r in real_test["results"]:
        if not r["ok"]:
            print(f"  {r['id']} ref={r['phone']} got={r['digits']} | say: {rows_by_id[r['id']]['syllables']}"
                  f" | heard: {r['syllables']}")

    report = {
        "device": device, "torch": torch.__version__,
        "init_from": args.init_from,
        "n_total_params": n_total, "n_trainable_params": n_train,
        "freeze_blocks": args.freeze_blocks,
        "dataset": {
            "tts_base": {"total": len(tts_rows), "train": len(tts_train_ids), "val": len(tts_val_ids)},
            "tts_place": {"total": len(place_rows), "train": len(place_train_ids), "val": len(place_val_ids)},
            "real": {"total": len(real_all), "fit": len(real_fit_ids), "dev": len(real_dev_ids),
                     "train": len(real_train_ids), "test": len(real_test_ids),
                     "oversample": args.real_oversample},
            "train_samples_per_epoch": len(train_ids),
        },
        "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                        "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps,
                        "grad_clip": args.grad_clip, "specaug": args.specaug, "seed": args.seed},
        "best_epoch": best_ckpt["epoch"],
        "best_metrics": best_ckpt["metrics"],
        "final": {
            "tts_val": {"exact": tts_val["exact_match"], "ser": tts_val["ser"],
                        "breakdown": bd, "patterns": pd},
            "tts_place_val": {"exact": place_val["exact_match"], "ser": place_val["ser"]},
            "real_train": rtr, "real_dev": rdev, "real_test": rt,
        },
        "real_test_misses": [
            {"id": r["id"], "ref": r["phone"], "got": r["digits"],
             "say": rows_by_id[r["id"]]["syllables"], "heard": r["syllables"]}
            for r in real_test["results"] if not r["ok"]
        ],
        "total_train_time_min": round((time.time() - t_all) / 60, 2),
        "history": history,
        "checkpoint": (str(Path(args.out_best).relative_to(ROOT))
                       if str(Path(args.out_best)).startswith(str(ROOT)) else str(args.out_best)),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {Path(args.report).name} | checkpoint -> {report['checkpoint']}")
    print(f"total time: {report['total_train_time_min']} min")


if __name__ == "__main__":
    main()
