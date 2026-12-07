"""Training entry point for the A0/A2/A4/A5/A6 ablation.

Assumed interfaces (provided by the data / model agents):

  cellseg_data.CellBinDBDataset(manifest, split, size, train_mode)
      -> dict(image=(3,S,S) float, inst=(S,S) int32, sem=(1,S,S) float,
              tile_id=str, valid=(1,S,S) bool)

  wrap_model.build_model(cfg) -> nn.Module
      forward(x) -> (sem_logits, out1, out2, bnd_logits, aux)
      aux = {"class_prob", "class_prob_pass1", "pair_prob", "pair_prob_pass1"}

  losses.semantic_loss / boundary_loss / partition_loss / consistency_loss
  targets.instance_to_semantic / instance_to_boundary / instance_to_window_class

The ablation is a config flag, not a code fork -- that is the point of the
architecture: the same network with the side branch switched on/off.

    python train.py --cfg A5 --manifest manifest.json --hiera /root/cellseg/ckpt/sam2_hiera_large.pt \
        --out /home/waas/cellseg/work/A5 --epochs 20 --bs 8 --size 352
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))

from cellseg_data import CellBinDBDataset            # noqa: E402
from wrap_model import build_model                   # noqa: E402
import targets                                       # noqa: E402
import losses as L                                   # noqa: E402
from gfb_module import PARTITIONS, ALL_PAIRS         # noqa: E402

# pair_same[c, k] = class c declares pair k same-instance  (15, 6)
_PAIR_SAME = torch.tensor(
    [[1.0 if p[i] == p[j] else 0.0 for (i, j) in ALL_PAIRS] for p in PARTITIONS],
    dtype=torch.float32,
)

# ---------------------------------------------------------------- ablation map
# mode: "edge" = independent per-pair head (A0/A4), "partition" = 15-class joint
# feedback: predict -> re-average within predicted groups -> predict again
# consistency: self-supervised term between overlapping windows
CFG = {
    "B0": dict(mode="partition", feedback=False, consistency=False, boundary=False, use_gfb=False),
    "A0": dict(mode="edge",      feedback=False, consistency=False, boundary=True),
    "A1": dict(mode="edge",      feedback=False, consistency=False, boundary=True),  # + motif pruning at eval
    "A2": dict(mode="partition", feedback=False, consistency=False, boundary=True),
    "A4": dict(mode="edge",      feedback=True,  consistency=False, boundary=True),
    "A5": dict(mode="partition", feedback=True,  consistency=False, boundary=True),
    "A6": dict(mode="partition", feedback=True,  consistency=True,  boundary=True),
    # diagnostic variants (2026-11-07): where does the harm come from?
    "A5D": dict(mode="partition", feedback=True, consistency=False, boundary=True,
                detach_side=True),
    "A5L": dict(mode="partition", feedback=True, consistency=False, boundary=True,
                w_bnd=0.1, w_part=0.05),
    # fine_bnd: boundary head at 1/2 resolution (direct fix for under-separation)
    "A0F": dict(mode="edge", feedback=False, consistency=False, boundary=True, fine_bnd=True),
    # seed_head: learned centre heatmap -> watershed markers (targets under-segmentation)
    "A2S": dict(mode="partition", feedback=False, consistency=False, boundary=True, seed_head=True),
    "A0S": dict(mode="edge", feedback=False, consistency=False, boundary=True, seed_head=True),
}

W_SEM, W_BND, W_PART, W_CONS = 1.0, 0.5, 0.2, 0.1


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_partition_loss(aux, inst, full_class, valid, supervision, beta, d_coef):
    if supervision == "strict":
        return L.partition_loss_from_aux(aux, full_class), {}
    logits = aux["class_logits"]
    if supervision == "weighted":
        return L.weighted_partition_loss(logits, full_class, beta)
    if supervision == "partial":
        constraint_class, known, same, allowed = targets.partition_constraint_masks(inst, valid)
        return L.partial_partition_loss(logits, constraint_class, known, same, allowed, beta, d_coef=d_coef)
    raise ValueError(f"unknown partition supervision: {supervision}")


def epoch_pass(model, loader, device, optim_, scaler, cfg, train: bool, limit: int = 0,
               sched_=None, ema=None, ema_decay: float = 0.999, partition_d_coef: float = 0.5):
    total, n = 0.0, 0
    log, partition_totals = {}, {}
    model.train(train)
    # Validation retains the original strict loss. Only training masks feed the
    # new targets, and the model receives only the image in every mode.
    supervision = cfg.get("partition_supervision", "strict") if train else "strict"
    if supervision != "strict" or hasattr(model, "gfb_head"):
        model.gfb_head.return_class_logits = supervision != "strict"
    beta = cfg.get("partition_beta", 4.0)
    for step, batch in enumerate(loader):
        if limit and step >= limit:
            break
        img = batch["image"].to(device, non_blocking=True)
        inst = batch["inst"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16,
                                                           enabled=torch.cuda.is_available()):
            sem, o1, o2, bnd, aux = model(img)
            sem_t = (inst > 0).float().unsqueeze(1)
            loss_sem = L.semantic_loss(sem.float(), sem_t)
            loss = W_SEM * loss_sem
            parts = {"sem": float(loss_sem.detach())}

            gt_cls, valid_win = targets.instance_to_window_class(inst, stride=4)

            if cfg["boundary"] and bnd is not None:
                bnd_t = targets.instance_to_boundary(inst, stride=(2 if cfg.get("fine_bnd") else 4))   # (B,1,H/4,W/4)
                assert bnd.shape[-2:] == bnd_t.shape[-2:], (
                    "boundary logits %s vs target %s" % (tuple(bnd.shape[-2:]), tuple(bnd_t.shape[-2:])))
                loss_bnd = L.boundary_loss(bnd.float(), bnd_t, pos_weight=10.0)
                loss = loss + cfg.get("w_bnd", W_BND) * loss_bnd
                parts["bnd"] = float(loss_bnd.detach())

            if cfg.get("use_gfb", True) and aux and "pair_prob" in aux:
                if cfg["mode"] == "partition":
                    assert aux["class_prob"].shape[-2:] == gt_cls.shape[-2:], (
                        "class_prob %s vs gt windows %s"
                        % (tuple(aux["class_prob"].shape[-2:]), tuple(gt_cls.shape[-2:])))
                    valid = batch.get("valid") if supervision == "partial" else None
                    if valid is not None:
                        valid = valid.to(device, non_blocking=True)
                    loss_part, counts = training_partition_loss(
                        aux, inst, gt_cls, valid, supervision, beta, partition_d_coef
                    )
                    for key, value in counts.items():
                        partition_totals[key] = partition_totals.get(key, 0) + value
                else:
                    # edge head: supervise the six pair logits directly, otherwise
                    # A0/A1/A4 would have no direct supervision at all and the
                    # "independent per-pair" baseline would be misnamed.
                    # NOTE: aux["pair_prob"] is already sigmoid output, and
                    # F.binary_cross_entropy is unsafe under autocast -- compute
                    # the BCE by hand in float32 instead.
                    pair_t = _PAIR_SAME.to(inst.device)[gt_cls.clamp_min(0)]  # (B,h,w,6)
                    pair_t = pair_t.permute(0, 3, 1, 2)                      # (B,6,h,w)
                    m = valid_win.unsqueeze(1).expand_as(pair_t)
                    p = aux["pair_prob"].float().clamp(1e-6, 1 - 1e-6)
                    bce = -(pair_t * torch.log(p) + (1.0 - pair_t) * torch.log(1.0 - p))
                    loss_part = (bce * m).sum() / m.sum().clamp_min(1)
                loss = loss + cfg.get("w_part", W_PART) * loss_part
                parts["part"] = float(loss_part.detach())

            if cfg.get("seed_head") and aux and "center" in aux:
                ctr_t = targets.instance_to_center(inst, stride=4, sigma=1.0)
                loss_ctr = L.boundary_loss(aux["center"].float(), ctr_t, pos_weight=5.0)
                loss = loss + cfg.get("w_ctr", 0.5) * loss_ctr
                parts["ctr"] = float(loss_ctr.detach())

            if cfg["consistency"] and aux and "pair_prob_pass1" in aux:
                loss_cons = L.consistency_loss(aux["pair_prob_pass1"].float(),
                                               aux["pair_prob"].float(),
                                               valid_win=valid_win)
                loss = loss + W_CONS * loss_cons
                parts["cons"] = float(loss_cons.detach())

        loss_value = float(loss.detach())
        if supervision != "strict" and not math.isfinite(loss_value):
            raise FloatingPointError(f"non-finite {supervision} training loss at step {step}")
        if train:
            optim_.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim_)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optim_)
            scaler.update()
            if sched_ is not None:
                sched_.step()
            if ema is not None:
                with torch.no_grad():
                    for name, prm in model.named_parameters():
                        if prm.requires_grad and name in ema:
                            ema[name].mul_(ema_decay).add_(prm.detach().float(),
                                                            alpha=1.0 - ema_decay)

        total += float(loss.detach())
        n += 1
        for k, v in parts.items():
            log[k] = log.get(k, 0.0) + v
        if train and step % 20 == 0:
            print("  step %4d  loss %.4f  %s" % (step, float(loss.detach()),
                  " ".join("%s=%.3f" % (k, v) for k, v in parts.items())), flush=True)
    averages = {k: v / max(n, 1) for k, v in log.items()}
    for key, value in partition_totals.items():
        averages[key] = int(value) if key.startswith("n_") else float(value)
    return total / max(n, 1), averages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=sorted(CFG))
    ap.add_argument("--arch", choices=("baseline", "haar"), default="baseline",
                    help="round-02 Haar side branch (A2FT only); default is unchanged")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hiera", default="/root/cellseg/ckpt/sam2_hiera_large.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--save-epoch", type=int, default=None, metavar="N",
                    help="also save the post-epoch N EMA in epN.pth (same schema as best/last)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100, help="linear warmup steps")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay for saved weights")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--finetune-encoder", action="store_true")
    ap.add_argument("--partition-supervision", choices=("strict", "weighted", "partial"), default="strict")
    ap.add_argument("--partition-beta", type=float, choices=(4.0,), default=4.0)
    ap.add_argument("--measure-peak", action="store_true", help="log CUDA peak memory for a full training epoch")
    ap.add_argument("--limit-batches", type=int, default=0, help="smoke test only")
    args = ap.parse_args()
    if args.save_epoch is not None and not 1 <= args.save_epoch <= args.epochs:
        ap.error("--save-epoch must be in 1..--epochs")

    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(CFG[args.cfg], arch=args.arch,
               partition_supervision=args.partition_supervision, partition_beta=args.partition_beta)
    if args.partition_supervision != "strict" and (args.cfg != "A2" or args.arch != "baseline"):
        ap.error("weighted and partial supervision require --cfg A2 --arch baseline")
    if args.arch == "haar" and (args.cfg != "A2" or not args.finetune_encoder or args.size % 32):
        ap.error("--arch haar requires --cfg A2 --finetune-encoder and --size divisible by 32")

    model = build_model(dict(hiera_ckpt=args.hiera, mode=cfg["mode"], arch=cfg["arch"],
                             feedback=cfg["feedback"], boundary=cfg["boundary"],
                             detach_side=cfg.get("detach_side", False),
                             fine_bnd=cfg.get("fine_bnd", False),
                             seed_head=cfg.get("seed_head", False),
                             finetune_encoder=args.finetune_encoder)).to(device)

    train_ds = CellBinDBDataset(args.manifest, "train", args.size, train_mode=True)
    val_ds = CellBinDBDataset(args.manifest, "val", args.size, train_mode=False)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optim_ = optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(len(train_dl), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup = min(args.warmup, max(total_steps // 10, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = optim.lr_scheduler.LambdaLR(optim_, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    ema = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    def state_for_save():
        sd = model.state_dict()
        for k, v in ema.items():
            sd[k] = v.to(sd[k].dtype)
        return sd

    print("cfg=%s  %s" % (args.cfg, cfg))
    n_trainable = sum(p.numel() for p in params)
    n_haar = sum(p.numel() for p in model.haar.parameters() if p.requires_grad) if model.haar is not None else 0
    print("train %d / val %d tiles  trainable %.1fM (%d)  haar_trainable=%d"
          % (len(train_ds), len(val_ds), n_trainable / 1e6, n_trainable, n_haar))

    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss", "sec"])

    best = float("inf")
    partition_d_coef = 0.5
    for ep in range(1, args.epochs + 1):
        measure_peak = (args.measure_peak or args.limit_batches > 0) and device.type == "cuda"
        if measure_peak:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        tr, tr_parts = epoch_pass(model, train_dl, device, optim_, scaler, cfg, True,
                                  args.limit_batches, sched_=sched,
                                  ema=ema, ema_decay=args.ema, partition_d_coef=partition_d_coef)
        if args.partition_supervision != "strict":
            n_f, n_d = tr_parts["n_F"], tr_parts["n_D"]
            sumw_f, sumw_d = tr_parts["sumw_F"], tr_parts["sumw_D"]
            ratio = sumw_d / sumw_f if sumw_f else (float("inf") if sumw_d else 0.)
            print(f"partition epoch={ep} mode={args.partition_supervision} n_F={n_f} n_D={n_d} "
                  f"n_D_sep={tr_parts.get('n_D_sep', 0)} n_D_same={tr_parts.get('n_D_same', 0)} "
                  f"sumw_F={sumw_f:.3f} sumw_D={sumw_d:.3f} sumw_D/F={ratio:.6f} "
                  f"d_coef={partition_d_coef:.2f}", flush=True)
            if args.partition_supervision == "partial" and partition_d_coef == 0.5 and n_d > 6 * n_f:
                partition_d_coef = 0.25
                print(f"partition epoch={ep} n_D>6*n_F: d_coef=0.25 for the remaining run", flush=True)
        if measure_peak:
            torch.cuda.synchronize(device)
            print("train_peak arch=%s steps=%d bs=%d size=%d allocated_GiB=%.6f reserved_GiB=%.6f sec=%.3f"
                  % (args.arch, min(len(train_dl), args.limit_batches), args.bs, args.size,
                     torch.cuda.max_memory_allocated(device) / 2**30,
                     torch.cuda.max_memory_reserved(device) / 2**30, time.time() - t0), flush=True)
        va, va_parts = epoch_pass(model, val_dl, device, None, scaler, cfg, False,
                                  args.limit_batches)
        dt = time.time() - t0
        print("epoch %d/%d  train %.4f  val %.4f  %.0fs  (%s)"
              % (ep, args.epochs, tr, va, dt,
                 " ".join("%s=%.3f" % kv for kv in tr_parts.items())), flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, sched.get_last_lr()[0], tr, va, round(dt, 1)])

        ckpt = os.path.join(args.out, "last.pth")
        payload = {"model": state_for_save(), "cfg": cfg, "epoch": ep, "args": vars(args)}
        torch.save(payload, ckpt)
        if ep == args.save_epoch:
            fixed_path = os.path.join(args.out, "ep%d.pth" % ep)
            torch.save(payload, fixed_path)
            print("  saved fixed epoch=%d arch=%s %s" % (ep, args.arch, fixed_path), flush=True)
        if va < best:
            best = va
            torch.save(payload, os.path.join(args.out, "best.pth"))
        del payload
        print("  saved %s (best val %.4f)" % (ckpt, best), flush=True)

    with open(os.path.join(args.out, "done.json"), "w", encoding="utf-8") as f:
        json.dump({"cfg": args.cfg, "best_val": best, "epochs": args.epochs}, f, indent=2)
    print("DONE", args.out)


if __name__ == "__main__":
    main()
