"""Cellpose baseline on the same test split, scored by the same evaluator.

The protocol rules say native instance baselines keep their native decoders, so
Cellpose predictions are NOT passed through our watershed: they are scored
directly, under both evaluation paths (identity-preserving vs binary+8-connected).

    python cellpose_eval.py --manifest /home/waas/cellseg/work/manifest_split.json \
        --split test --model cyto3 --out /home/waas/cellseg/work/eval_cellpose_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from corrected_eval import macro_average, object_stats, pixel_stats  # noqa: E402


def eval_one(gt: np.ndarray, pred: np.ndarray) -> dict:
    gt = np.asarray(gt, dtype=np.int32)
    pred = np.asarray(pred, dtype=np.int32)
    corr = object_stats(gt, pred)
    from scipy import ndimage as ndi
    s8 = ndi.generate_binary_structure(2, 2)
    pinned = object_stats(ndi.label(gt > 0, structure=s8)[0], ndi.label(pred > 0, structure=s8)[0])
    pix = pixel_stats(gt, pred)
    return {"pq_corrected": corr.pq, "rq_corrected": corr.rq, "sq_corrected": corr.sq,
            "pq_pinned": pinned.pq, "rq_pinned": pinned.rq, "sq_pinned": pinned.sq,
            "merge_corrected": corr.merge_events, "split_corrected": corr.split_events,
            "dice": pix["dice"], "n_gt": corr.n_true, "n_pred": corr.n_pred}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="cyto3")
    ap.add_argument("--diameter", type=float, default=0.0, help="0 = estimate per image")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from cellpose import models

    model = models.CellposeModel(gpu=True, model_type=args.model)
    with open(args.manifest, "r", encoding="utf-8") as f:
        entries = [e for e in json.load(f) if e.get("split") == args.split]
    os.makedirs(args.out, exist_ok=True)
    print("tiles:", len(entries), "model:", args.model)

    rows = []
    for i, e in enumerate(entries, 1):
        img = tifffile.imread(e["img"])
        if img.ndim == 3 and img.shape[-1] not in (1, 3) and img.shape[0] in (1, 3):
            img = np.moveaxis(img, 0, -1)
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        if img.dtype != np.float32 and img.dtype != np.uint16:
            img = img.astype(np.float32)
        gt = tifffile.imread(e["instancemask"]).astype(np.int32)
        masks, _flows, _styles = model.eval(img, diameter=None if args.diameter <= 0 else args.diameter,
                                            channels=[0, 0])
        r = eval_one(gt, masks.astype(np.int32))
        r["tile_id"] = e["tile_id"]
        r["stain"] = e.get("stain", "?")
        rows.append(r)
        if i % 20 == 0 or i == len(entries):
            print("  %d/%d" % (i, len(entries)), flush=True)

    keys = ["tile_id", "stain"] + sorted(k for k in rows[0] if k not in ("tile_id", "stain"))
    with open(os.path.join(args.out, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    macro = macro_average([{k: v for k, v in r.items() if k not in ("tile_id", "stain")} for r in rows])
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "n_tiles_scored": len(rows), "model": args.model,
                   "macro": macro}, f, ensure_ascii=False, indent=2)
    print("PQ corrected %.4f | pinned %.4f | Dice %.4f"
          % (macro["pq_corrected"] or -1, macro["pq_pinned"] or -1, macro["dice"] or -1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
