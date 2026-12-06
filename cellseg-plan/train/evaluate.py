"""Instance recovery + the two evaluation paths (pinned vs corrected).

WHAT THIS DOES
--------------
Given per-tile probability maps produced by `infer.py`, this script

  1. converts the semantic probability into an instance labelling with a
     marker-controlled watershed whose parameters are FIXED (validation-set
     values, identical for every method -- this is a hard rule of the paper);
  2. scores that labelling twice:
       (a) the *corrected* path: identity is taken from the label values
           (audit/corrected_eval.py);
       (b) the *pinned* path: the same arrays are replaced by their binary
           foreground and re-derived as 8-connected components, which is what
           the official entry point does to both ground truth and prediction.
  3. writes per-image CSV + a summary JSON with image-macro means.

The point of (b) is not to reproduce the upstream numbers exactly -- it is to
measure what changes when instance identity is removed before scoring.

INPUTS
------
--pred-dir   directory of `<tile_id>.npz`, each with `sem` (H,W) in [0,1]
             and optionally `bnd` (H,W) in [0,1]
--manifest   manifest.json produced by build_manifest.py
--split      train|val|test (default test)
--out        output directory

USAGE
-----
    python evaluate.py --pred-dir preds --manifest manifest.json \
        --split test --out results_watershed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import gaussian
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
from corrected_eval import ObjectStats, macro_average, object_stats, pixel_stats  # noqa: E402

S8 = ndi.generate_binary_structure(2, 2)
S4 = ndi.generate_binary_structure(2, 1)

# ---------------------------------------------------------------------------
# Fixed post-processing parameters. They live in one place, are set once on the
# validation split, and are shared by every method (paper: "watershed parameters
# fixed once for every method"). Never tune these per image.
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "fg_thr": 0.50,          # foreground threshold on the semantic probability
    "min_distance": 3,       # peak spacing, in pixels
    "sigma": 1.0,            # smoothing of the distance transform
    "bnd_thr": 0.50,         # boundary threshold, used only for the seed variant
    "seed_mode": "distance",  # "distance" | "boundary"
    "elev": "dist",          # "dist" | "bnd" | "dist_bnd" (watershed surface)
}



def merge_by_pair(labels: np.ndarray, pair: np.ndarray, thr: float) -> np.ndarray:
    """Inference-time grouping operator: merge adjacent watershed regions whose
    predicted same-instance probability (mean over the shared boundary) exceeds
    ``thr``. The pair map is at 1/4 resolution (6 channels = K4 pairs, raster
    order 0 1 / 2 3)."""
    import torch
    import torch.nn.functional as F

    h, w = labels.shape
    p = torch.from_numpy(np.asarray(pair, dtype=np.float32))[None]
    p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0].numpy()
    horiz = 0.5 * (p[0] + p[5])          # pairs (0,1) and (2,3)
    vert = 0.5 * (p[1] + p[4])           # pairs (0,2) and (1,3)

    lr, rr = labels[:, :-1], labels[:, 1:]
    m = (lr > 0) & (rr > 0) & (lr != rr)
    ld, rd = labels[:-1, :], labels[1:, :]
    m2 = (ld > 0) & (rd > 0) & (ld != rd)

    a = np.concatenate([lr[m], ld[m2]]).astype(np.int64)
    b = np.concatenate([rr[m], rd[m2]]).astype(np.int64)
    ww = np.concatenate([horiz[:, :-1][m], vert[:-1, :][m2]])
    if a.size == 0:
        return labels
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = int(labels.max()) + 1
    key = lo * n + hi
    uk, inv = np.unique(key, return_inverse=True)
    sums = np.zeros(len(uk))
    cnt = np.zeros(len(uk))
    np.add.at(sums, inv, ww)
    np.add.at(cnt, inv, 1)
    mean = sums / np.maximum(cnt, 1)

    parent = np.arange(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k, val in zip(uk, mean):
        if val >= thr:
            x, y = int(k // n), int(k % n)
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

    remap = np.zeros(n, dtype=np.int32)
    roots = {}
    for i in range(1, n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots) + 1
        remap[i] = roots[r]
    return remap[labels]

def watershed_instances(prob: np.ndarray, bnd: Optional[np.ndarray] = None,
                        p: Dict[str, float] = None,
                        ctr: Optional[np.ndarray] = None) -> np.ndarray:
    """Marker-controlled watershed -> int32 instance labels.

    seed_mode="distance"  : peaks of the smoothed distance transform (current default)
    seed_mode="boundary"  : seeds = foreground minus the boundary band, then
                            connected components (the GFB seed path)

    elev controls the *surface* the watershed floods:
      "dist"     : -distance transform (classic; what we report by default)
      "bnd"      : the boundary probability itself (high = ridge to cut along)
      "dist_bnd" : -dist + boundary, i.e. interior low, boundary high
    """
    p = dict(DEFAULT_PARAMS, **(p or {}))
    fg = prob >= p["fg_thr"]
    if not np.any(fg):
        return np.zeros(prob.shape, dtype=np.int32)

    if p["seed_mode"] == "center" and ctr is not None:
        coords = peak_local_max(ctr, min_distance=1, threshold_abs=0.30, labels=fg,
                                exclude_border=False)
        markers = np.zeros(prob.shape, dtype=np.int32)
        if coords.size == 0:
            markers[fg] = 1
        else:
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        dist = ndi.distance_transform_edt(fg)
        labels = watershed(-gaussian(dist, sigma=p["sigma"], preserve_range=True),
                           markers, mask=fg)
        return labels.astype(np.int32, copy=False)
    if p["seed_mode"] == "boundary" and bnd is not None:
        seed_area = fg & (bnd < p["bnd_thr"])
        if not np.any(seed_area):
            seed_area = fg
        markers, n = ndi.label(seed_area, structure=S4)
        if n == 0:
            return np.zeros(prob.shape, dtype=np.int32)
        labels = watershed(bnd, markers, mask=fg)
    else:
        dist = ndi.distance_transform_edt(fg)
        dist = gaussian(dist, sigma=p["sigma"], preserve_range=True)
        coords = peak_local_max(dist, min_distance=int(p["min_distance"]),
                                labels=fg, exclude_border=False)
        markers = np.zeros(prob.shape, dtype=np.int32)
        if coords.size == 0:
            markers[fg] = 1
        else:
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)

        elev = p.get("elev", "dist")
        if elev != "dist" and bnd is not None:
            dist_n = dist / max(float(dist.max()), 1e-6)
            if elev == "bnd":
                surface = bnd
            else:  # dist_bnd
                surface = bnd - dist_n
            labels = watershed(surface, markers, mask=fg)
        else:
            labels = watershed(-dist, markers, mask=fg)
    return labels.astype(np.int32, copy=False)


def _connected(binary: np.ndarray) -> np.ndarray:
    """8-connected components, i.e. what the pinned entry point re-derives."""
    return ndi.label(binary, structure=S8)[0].astype(np.int32, copy=False)


def eval_one(gt: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    """Score one tile under both paths."""
    gt = np.asarray(gt, dtype=np.int32)
    pred = np.asarray(pred, dtype=np.int32)

    corr: ObjectStats = object_stats(gt, pred)
    pinned: ObjectStats = object_stats(_connected(gt > 0), _connected(pred > 0))
    pix = pixel_stats(gt, pred)

    return {
        "pq_corrected": corr.pq, "rq_corrected": corr.rq, "sq_corrected": corr.sq,
        "tp_corrected": corr.tp, "n_gt": corr.n_true, "n_pred": corr.n_pred,
        "merge_corrected": corr.merge_events, "split_corrected": corr.split_events,
        "pq_pinned": pinned.pq, "rq_pinned": pinned.rq, "sq_pinned": pinned.sq,
        "tp_pinned": pinned.tp, "n_gt_pinned": pinned.n_true, "n_pred_pinned": pinned.n_pred,
        "dice": pix["dice"], "iou": pix["iou"],
        "precision": pix["precision"], "recall": pix["recall"],
    }


def _load_split(manifest_path: str, split: str) -> List[dict]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    entries = m["entries"] if isinstance(m, dict) and "entries" in m else m
    return [e for e in entries if e.get("split") == split]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-mode", default="distance", choices=["distance", "boundary", "center"])
    ap.add_argument("--elev", default="dist", choices=["dist", "bnd", "dist_bnd"])
    ap.add_argument("--merge-thr", type=float, default=0.0,
                    help=">0 enables the region-merging grouping operator")
    ap.add_argument("--min-distance", type=int, default=DEFAULT_PARAMS["min_distance"])
    ap.add_argument("--fg-thr", type=float, default=DEFAULT_PARAMS["fg_thr"])
    args = ap.parse_args()

    params = dict(DEFAULT_PARAMS, seed_mode=args.seed_mode,
                  min_distance=args.min_distance, fg_thr=args.fg_thr, elev=args.elev)
    entries = _load_split(args.manifest, args.split)
    if not entries:
        raise SystemExit("no tiles for split %r in %s" % (args.split, args.manifest))
    os.makedirs(args.out, exist_ok=True)

    rows: List[dict] = []
    missing = 0
    for e in entries:
        tid = e["tile_id"]
        npz_path = os.path.join(args.pred_dir, tid.replace("/", "__") + ".npz")
        if not os.path.exists(npz_path):
            missing += 1
            continue
        z = np.load(npz_path)
        prob = z["sem"]
        bnd = z["bnd"] if "bnd" in z.files else None
        ctr = np.asarray(z["ctr"], dtype=np.float32) if "ctr" in z.files else None
        pair = z["pair"] if "pair" in z.files else None
        gt = tifffile.imread(e["instancemask"]).astype(np.int32)
        pred = watershed_instances(prob, bnd, params, ctr=ctr)
        if args.merge_thr > 0 and pair is not None:
            pred = merge_by_pair(pred, pair, args.merge_thr)
        r = eval_one(gt, pred)
        r["tile_id"] = tid
        r["stain"] = e.get("stain", "?")
        rows.append(r)

    if missing:
        print("WARNING: %d tiles had no prediction file" % missing)

    csv_path = os.path.join(args.out, "per_image.csv")
    keys = ["tile_id", "stain"] + sorted(k for k in rows[0] if k not in ("tile_id", "stain"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # image-macro means over the tiles that exist
    macro = macro_average([{k: v for k, v in r.items() if k not in ("tile_id", "stain")}
                           for r in rows])
    summary = {
        "split": args.split,
        "n_tiles_scored": len(rows),
        "n_tiles_missing": missing,
        "params": params,
        "macro": macro,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("tiles scored: %d (missing %d)" % (len(rows), missing))
    for k in ("pq_corrected", "pq_pinned", "rq_corrected", "rq_pinned",
              "sq_corrected", "sq_pinned", "dice"):
        v = macro.get(k)
        print("  %-14s %s" % (k, "n/a" if v is None else "%.4f" % v))
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
