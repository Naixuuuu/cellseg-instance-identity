"""Run a trained checkpoint over a split and save probability maps.

Each tile produces `<tile_id with / -> __>.npz` with:
    sem : (H,W) float16  semantic probability at NATIVE resolution
    bnd : (H,W) float16  boundary probability (absent if the model has no head)
    part: (15,size//4-1,size//4-1) float16  window posterior (--export-part only)

Inference follows the training geometry: image resized to `size` (352 by
default), network forward, then the probability map is resized back to the
tile's native resolution so that the watershed and the metrics operate in the
label coordinate system (labels are never resized here).

    python infer.py --ckpt /home/waas/cellseg/work/run_A5/best.pth \
        --manifest /home/waas/cellseg/work/manifest_split.json \
        --split test --out /home/waas/cellseg/work/pred_A5_test
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))

from cellseg_data import load_image, resize_image   # noqa: E402
from wrap_model import build_model                  # noqa: E402


def build_from_ckpt(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    a = ck["args"]
    model = build_model({
        "hiera_ckpt": a["hiera"],
        "mode": cfg["mode"], "arch": cfg.get("arch", "baseline"),
        "feedback": cfg["feedback"],
        "boundary": cfg["boundary"],
        "detach_side": bool(cfg.get("detach_side", False)),
        "fine_bnd": bool(cfg.get("fine_bnd", False)),
        "seed_head": bool(cfg.get("seed_head", False)),
        "finetune_encoder": bool(a.get("finetune_encoder", False)),
    })
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), a, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--export-part", action="store_true",
                    help="include the 15-class window posterior as fp16 key 'part'")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, a, cfg = build_from_ckpt(args.ckpt, device)
    size = int(a["size"])
    print("checkpoint: %s  cfg=%s  size=%d" % (os.path.basename(args.ckpt), cfg, size))

    with open(args.manifest, "r", encoding="utf-8") as f:
        entries = [e for e in json.load(f) if e.get("split") == args.split]
    if args.limit:
        entries = entries[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    print("tiles: %d (split=%s)" % (len(entries), args.split))

    for i, e in enumerate(entries, 1):
        img = load_image(e["img"])                       # (H,W,3) float [0,1]
        h, w = img.shape[:2]
        x = resize_image(img, size)                      # (size,size,3)
        # MUST match the training pipeline (cellseg_data.py applies ImageNet
        # mean/std); without this the model sees a different input distribution.
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
        with torch.no_grad():
            sem, o1, o2, bnd, aux = model(t)
            p = torch.sigmoid(sem.float())[0, 0]
            p = F.interpolate(p[None, None], size=(h, w), mode="bilinear",
                              align_corners=False)[0, 0]
            out = {"sem": p.half().cpu().numpy()}
            if bnd is not None:
                bp = torch.sigmoid(bnd.float())[0, 0]
                bp = F.interpolate(bp[None, None], size=(h, w), mode="bilinear",
                                   align_corners=False)[0, 0]
                out["bnd"] = bp.half().cpu().numpy()
            if aux and "pair_prob" in aux:
                # 1/4-resolution pairwise same-instance probabilities, used by the
                # inference-time grouping operator (region merging).
                out["pair"] = aux["pair_prob"][0].half().cpu().numpy()
            if aux and "center" in aux:
                c = torch.sigmoid(aux["center"].float())[0, 0]
                c = F.interpolate(c[None, None], size=(h, w), mode="bilinear",
                                  align_corners=False)[0, 0]
                out["ctr"] = c.half().cpu().numpy()
            if args.export_part:
                if not aux or "class_prob" not in aux:
                    raise ValueError("--export-part requires a 15-class partition head")
                part = aux["class_prob"]
                nwin = size // 4 - 1
                if tuple(part.shape) != (1, 15, nwin, nwin):
                    raise ValueError(f"unexpected class_prob shape {tuple(part.shape)} for size={size}")
                out["part"] = part[0].half().cpu().numpy()
        name = e["tile_id"].replace("/", "__") + ".npz"
        np.savez_compressed(os.path.join(args.out, name), **out)
        if i % 50 == 0 or i == len(entries):
            print("  %d/%d" % (i, len(entries)), flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
