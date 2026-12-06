"""How AMBIGUOUS are the mixed cells really? Distribution of majority share.

The earlier "ambiguous %" counted any cell containing >1 instance. But a cell that
is 98% one instance and 2% another is not really ambiguous. What matters is the
share of cells whose majority is close to 50/50.

Also: for s=2 vs s=4, quantify how many cells need a *hard* decision at all.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_majority_share.json"

S_LIST = [2, 4, 8]


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d" % len(files))

    # histogram of majority share, bucketed
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    hist = {s: collections.Counter() for s in S_LIST}
    mixed_cells = collections.Counter()
    total_cells = collections.Counter()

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
            c, n = uq[:, 0], cnt
            n_cells = H * W
            tot = np.bincount(c, weights=n, minlength=n_cells)
            order = np.lexsort((-n, c))
            cs, ns = c[order], n[order]
            first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
            best = np.zeros(n_cells); best[cs[first]] = ns[first]
            occ = tot > 0
            share = best[occ] / tot[occ]
            total_cells[s] += int(occ.sum())
            ndist = np.bincount(c, minlength=n_cells)
            mixed_cells[s] += int((ndist[occ] > 1).sum())
            for lo, hi in zip(edges[:-1], edges[1:]):
                if hi == 1.0:
                    m = (share >= lo) & (share <= hi)
                else:
                    m = (share >= lo) & (share < hi)
                hist[s][(lo, hi)] += int(m.sum())
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 100)
    print("DISTRIBUTION OF MAJORITY SHARE PER COARSE CELL")
    print("=" * 100)
    S = {}
    for s in S_LIST:
        n = total_cells[s]
        if n == 0:
            continue
        d = {}
        print("stride %d   cells=%d   mixed cells=%d (%.3f%%)" % (
            s, n, mixed_cells[s], 100.0 * mixed_cells[s] / n))
        for (lo, hi) in zip(edges[:-1], edges[1:]):
            v = hist[s][(lo, hi)]
            d["%.2f-%.2f" % (lo, hi)] = v
            print("    majority in [%.2f, %.2f): %10d  (%.4f%%)" % (
                lo, hi, v, 100.0 * v / n))
        S[str(s)] = dict(n_cells=int(n), mixed_cells=int(mixed_cells[s]),
                         mixed_pct=100.0 * mixed_cells[s] / n,
                         share_histogram=d)
        print()

    print("=" * 100)
    print("THE DECISIVE NUMBERS")
    print("=" * 100)
    for s in S_LIST:
        n = total_cells[s]
        if n == 0:
            continue
        # cells where the majority is weak (< 0.8) -- a genuinely hard decision
        weak = sum(v for (lo, hi), v in hist[s].items() if lo < 0.8)
        print("  stride %-3d  cells with majority < 0.80 : %8d  (%.4f%%)" % (
            s, weak, 100.0 * weak / n))
    print()
    print("  => these are the cells where 'which instance does this cell belong to'")
    print("     has no good answer. Everything else has a clear majority.")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
