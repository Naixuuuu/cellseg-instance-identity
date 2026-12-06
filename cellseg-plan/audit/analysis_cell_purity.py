"""Why does stride 4 have 17% ambiguous cells? Quantify what a cell contains.

For each stride s, report for every coarse cell:
  * how many distinct instance ids its pixels belong to
  * the share of cells with 1 / 2 / 3 / >=4 distinct ids
  * the majority share (max count / cell size) -- how dominant the majority is
  * how much foreground mass sits in non-majority instances (label noise)

This tells us whether the ambiguity at s=4 is "one stray pixel" (harmless) or a
genuine 50/50 mix (target undefined).
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_cell_purity.json"


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d" % len(files))

    S_LIST = [1, 2, 4, 8]
    agg = {s: {"n_cells": 0, "by_ndist": collections.Counter(),
               "majshare_sum": 0.0, "noise_sum": 0.0, "fg_sum": 0} for s in S_LIST}

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        for s in S_LIST:
            h, w = a.shape
            H, W = h // s, w // s
            aa = a[: H * s, : W * s]
            rows = np.arange(H * s) // s
            cols = np.arange(W * s) // s
            cell = (rows[:, None] * W + cols[None, :]).ravel()
            lab = aa.ravel().astype(np.int64)
            keep = lab > 0
            if not keep.any():
                continue
            cid, lid = cell[keep], lab[keep]
            uq, cnt = np.unique(np.stack([cid, lid], axis=1), axis=0, return_counts=True)
            c, l, n = uq[:, 0], uq[:, 1], cnt
            n_cells = H * W
            ndist = np.bincount(c, minlength=n_cells)          # distinct ids per cell
            tot = np.bincount(c, weights=n, minlength=n_cells)  # fg pixels per cell
            # majority share
            order = np.lexsort((-n, c))
            cs, ns = c[order], n[order]
            first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
            best = np.zeros(n_cells); best[cs[first]] = ns[first]
            occ = tot > 0
            majshare = best[occ] / tot[occ]
            noise = 1.0 - majshare                                   # fg mass not in majority
            A = agg[s]
            A["n_cells"] += int(occ.sum())
            A["by_ndist"].update(ndist[occ].tolist())
            A["majshare_sum"] += float(majshare.sum())
            A["noise_sum"] += float(noise.sum())
            A["fg_sum"] += int(tot.sum())
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 100)
    print("WHAT DOES ONE COARSE CELL CONTAIN?  (only cells with foreground)")
    print("=" * 100)
    print("%-6s %-12s %-10s %-10s %-10s %-12s %-14s %-14s" % (
        "stride", "cells", "1 id %", "2 ids %", "3+ ids %", "mean #ids", "mean maj share", "label noise %"))
    S = {}
    for s in S_LIST:
        A = agg[s]
        n = A["n_cells"]
        if n == 0:
            continue
        hist = A["by_ndist"]
        p1 = 100.0 * hist.get(1, 0) / n
        p2 = 100.0 * hist.get(2, 0) / n
        p3 = 100.0 * (n - hist.get(1, 0) - hist.get(2, 0)) / n
        mean_ids = sum(k * v for k, v in hist.items()) / n
        maj = A["majshare_sum"] / n
        noise = 100.0 * A["noise_sum"] / max(A["fg_sum"], 1)
        S[str(s)] = dict(n_cells=int(n), pct_1id=p1, pct_2id=p2, pct_3plus=p3,
                         mean_n_ids=mean_ids, mean_majority_share=maj,
                         fg_label_noise_pct=noise)
        print("%-6d %-12d %-10.2f %-10.2f %-10.2f %-12.3f %-14.4f %-14.3f" % (
            s, n, p1, p2, p3, mean_ids, maj, noise))
    print()
    print("Reading:")
    print("  mean maj share  = on average, what fraction of a cell's foreground pixels")
    print("                    belong to its single most common instance")
    print("  label noise %   = share of foreground mass that the majority-vote label")
    print("                    would MISASSIGN (a lower bound on target noise)")
    print()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
