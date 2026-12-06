"""At which feature-map scale can the GFB window still see instance structure?

Motivation
----------
The informative-window measurement (analysis_informative_fixed.py) used
S, K = 2, 2 directly on the full-resolution instance mask: one cell = 2x2 pixels,
one window = 4x4 pixels. That is the finest scale available, and it is the scale
at which the 13.12% informative share was measured.

A GFB head placed on a stride-s feature map sees cells that each aggregate s*s
mask pixels, so "is this window informative" must be re-measured at every
candidate placement. This script does that by aggregating the instance mask by a
factor A and recomputing the SAME usable / informative definition.

Definition (unchanged from analysis_informative_fixed.py):
  * a cell is the majority instance id over an A x A block
  * a cell is MIXED if the block contains > 1 distinct instance id
  * a cell is EMPTY if the block contains no foreground
  * a window (K x K cells) is USABLE  iff no cell is empty and no cell is mixed
  * a window is INFORMATIVE iff usable and it contains >= 2 distinct instances

A = 1 is the finest setting (a cell is a single mask pixel). A = 2 reproduces the
original 2x2-pixel-cell measurement. Note that a network feature map at stride s
sees cells that aggregate s x s mask pixels, i.e. A = s -- the image and the mask
have the same resolution, so there is no factor of two.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import tifffile

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")
OUT = os.path.join(AUDIT, "analysis_scale_for_gfb.json")

AGG = [1, 2, 3, 4, 6, 8, 16, 32]
K = 2
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def cell_stats(lab, a):
    H, W = lab.shape
    H2, W2 = H // a, W // a
    if H2 < K or W2 < K:
        return None

    # FIXED 2026-12-07: a cell is the a x a spatial block at (i, j).
    # The previous version built cell_idx in (i, j, di, dj) order while reading
    # pixels in raster (r, c) order; for a > 1 the two orders differ, neighbouring
    # cells get mixed together and the "mixed cell" share is inflated
    # (e.g. A=32: 81.49% before, 41.47% after). Verified over all 1,044 tiles.
    blocks = (lab[: H2 * a, : W2 * a]
              .reshape(H2, a, W2, a)
              .transpose(0, 2, 1, 3)
              .reshape(-1, a * a)
              .astype(np.int64))
    vals = np.sort(blocks, axis=1)
    nz = vals > 0
    new = np.ones_like(nz)
    new[:, 1:] = vals[:, 1:] != vals[:, :-1]
    n_distinct = (nz & new).sum(axis=1)
    empty = (n_distinct == 0)
    mixed = (n_distinct > 1)
    # representative label; only meaningful for pure non-empty cells
    major = np.where(mixed, 0, vals[:, -1])
    return (major.reshape(H2, W2), mixed.reshape(H2, W2),
            empty.reshape(H2, W2), n_distinct)


def count_windows(M, X, E):
    H, W = M.shape
    if H < K or W < K:
        return 0, 0, 0
    hh, ww = H - K + 1, W - K + 1

    def stack(A):
        return np.stack([A[i:i + hh, j:j + ww]
                         for i in range(K) for j in range(K)], axis=-1)

    Ms, Xs, Es = stack(M), stack(X), stack(E)
    usable = ~(Es.any(axis=-1) | Xs.any(axis=-1))
    first = Ms[..., 0]
    differs = np.zeros_like(usable)
    for k in range(1, K * K):
        differs |= (Ms[..., k] != first)
    informative = usable & differs
    return usable.size, int(usable.sum()), int(informative.sum())


def main():
    allf = sorted(glob.glob(os.path.join(INST, "*.tif")))
    files = allf[:LIMIT]
    print("tiles used: %d (of %d available)" % (len(files), len(allf)))

    acc = {a: dict(total=0, usable=0, informative=0, cells=0, mixed=0,
                   inst_sum=0.0, fg_cells=0) for a in AGG}

    for fi, p in enumerate(files):
        lab = tifffile.imread(p)
        if lab.ndim != 2:
            continue
        for a in AGG:
            r = cell_stats(lab, a)
            if r is None:
                continue
            M, X, E, nd = r
            s = acc[a]
            s["cells"] += int(M.size)
            s["mixed"] += int(X.sum())
            s["fg_cells"] += int((~E).sum())
            s["inst_sum"] += float(nd[~E.ravel()].sum())
            t, u, i = count_windows(M, X, E)
            s["total"] += t
            s["usable"] += u
            s["informative"] += i
        if (fi + 1) % 40 == 0:
            print("  %d/%d" % (fi + 1, len(files)))

    rows = []
    print()
    print("%-4s %-7s %-11s %-9s %-9s %-11s %-11s %-11s" %
          ("A", "stride", "mixed-cell%", "usable", "inform", "usable/all%",
           "inform/all%", "inst/cell"))
    print("-" * 78)
    for a in AGG:
        s = acc[a]
        if not s["total"]:
            continue
        mixed = 100.0 * s["mixed"] / s["cells"] if s["cells"] else float("nan")
        ua = 100.0 * s["usable"] / s["total"]
        ia = 100.0 * s["informative"] / s["total"]
        ipc = s["inst_sum"] / s["fg_cells"] if s["fg_cells"] else float("nan")
        rows.append(dict(agg=a, stride="1/%d" % a, mixed_cell_pct=round(mixed, 4),
                         usable_pct_of_all=round(ua, 4),
                         informative_pct_of_all=round(ia, 4),
                         instances_per_cell=round(ipc, 4),
                         total_windows=s["total"]))
        print("%-4d 1/%-5d %-11.4f %-9d %-9d %-11.4f %-11.4f %-11.4f" %
              (a, a, mixed, s["usable"], s["informative"], ua, ia, ipc))

    json.dump(dict(tiles=len(files), rows=rows),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
