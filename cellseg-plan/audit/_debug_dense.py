"""Debug: why does analysis_dense_subset.py report ~80-100% informative windows
when analysis_window_scale.py reported 4.64% for the same setting (s=2, k=2)?

Check the coarse() helper directly on one tile: how many cells have foreground,
how many got a nonzero majority label, and what the resulting window stats are.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
S, K = 2, 2


def coarse_debug(a, s):
    h, w = a.shape
    H, W = h // s, w // s
    aa = a[: H * s, : W * s]
    rows = np.arange(H * s) // s
    cols = np.arange(W * s) // s
    cell = (rows[:, None] * W + cols[None, :]).ravel()
    lab = aa.ravel().astype(np.int64)
    keep = lab > 0
    n_cells = H * W
    cid, lid = cell[keep], lab[keep]
    uq, cnt = np.unique(np.stack([cid, lid], axis=1), axis=0, return_counts=True)
    c, n = uq[:, 0], cnt
    major = np.zeros(n_cells, np.int64)
    tot = np.bincount(c, weights=n, minlength=n_cells)
    order = np.lexsort((-n, c))
    cs, ns = c[order], n[order]
    lid_sorted = lid[order]
    first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
    major[cs[first]] = lid_sorted[first]
    occ = tot > 0
    print("  coarse grid %d x %d = %d cells" % (H, W, n_cells))
    print("  cells with foreground        : %d" % int(occ.sum()))
    print("  cells with nonzero majority  : %d" % int((major > 0).sum()))
    print("  cells foreground but major==0: %d" % int((occ & (major == 0)).sum()))
    # how many cells are interior (all 4 pixels same label)?
    print("  cells that MIX >1 label      : %d" % int((np.bincount(c, minlength=n_cells) > 1).sum()))
    return major.reshape(H, W), occ.reshape(H, W), tot.reshape(H, W)


files = sorted(glob.glob(os.path.join(INST, "*.tif")))
a = tifffile.imread(files[0]).astype(np.int32, copy=False)
print("tile:", os.path.basename(files[0]))
major, occ, tot = coarse_debug(a, S)

H, W = major.shape
idx = np.arange(H * W).reshape(H, W)
wins = []
for dr in range(K):
    for dc in range(K):
        wins.append(idx[dr : H - K + 1 + dr, dc : W - K + 1 + dc])
wins = np.stack(wins, -1).reshape(-1, K * K)
m = major.ravel()[wins]
occw = occ.ravel()[wins]

print()
print("  windows total                : %d" % len(m))
print("  windows where all 4 cells have foreground (GT): %d (%.2f%%)" % (
    int(occw.all(1).sum()), 100.0 * occw.all(1).mean()))
print("  windows where all 4 majority labels > 0       : %d (%.2f%%)" % (
    int((m > 0).all(1).sum()), 100.0 * (m > 0).all(1).mean()))

mv = m[(m > 0).all(1)]
srt = np.sort(mv, axis=1)
ndist = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
print("  among those, >=2 distinct instances           : %d (%.2f%%)" % (
    int((ndist >= 2).sum()), 100.0 * (ndist >= 2).mean()))
print()
print("  --- reference from analysis_window_scale.py for this setting ---")
print("  that script used cells = stride-s blocks, required NO MIXED cell,")
print("  i.e. it also excluded any cell containing >1 instance. That extra")
print("  filter is the difference.")
mixw = (np.bincount(np.arange(0), minlength=1),)
