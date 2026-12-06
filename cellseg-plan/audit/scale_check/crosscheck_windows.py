"""Cross-check: run the ORIGINAL informative measurement and the NEW scale sweep
on the SAME tile and compare their window counts.

The two disagree in aggregate (31,751,956 all-windows for the original vs a much
smaller figure for the new A=2 case), and one of them must be wrong about how many
windows a tile yields. This script prints both, tile by tile, so the discrepancy
can be located instead of guessed at.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import tifffile

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")


def coarse(a, s):
    """Verbatim copy of the original aggregation."""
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
    n = cnt.astype(np.float64)
    major = np.zeros(n_cells, np.int64)
    tot = np.bincount(cid, weights=n, minlength=n_cells)
    # majority id per cell
    order = np.lexsort((n, uq[:, 0]))
    uq, n = uq[order], n[order]
    last = np.zeros(n_cells, np.int64)
    for c, l in zip(uq[:, 0], uq[:, 1]):
        last[c] = l
    major = last
    mixed = np.bincount(cid, minlength=n_cells) > 1
    return major.reshape(H, W), mixed.reshape(H, W), tot.reshape(H, W)


def windows_original(major, mixed, S, K):
    H, W = major.shape
    if H < K or W < K:
        return 0, 0, 0
    idx = np.arange(H * W).reshape(H, W)
    wins = []
    for dr in range(K):
        for dc in range(K):
            wins.append(idx[dr: H - K + 1 + dr, dc: W - K + 1 + dc])
    wins = np.stack(wins, -1).reshape(-1, K * K)
    m = major.ravel()[wins]
    mx = mixed.ravel()[wins]
    n_all = len(m)
    usable = (m > 0).all(1) & (~mx).all(1)
    n_usable = int(usable.sum())
    if n_usable == 0:
        return n_all, 0, 0
    mv = m[usable]
    srt = np.sort(mv, axis=1)
    ndist = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
    return n_all, n_usable, int((ndist >= 2).sum())


def main():
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))[:5]
    S, K = 2, 2
    print("original script constants:  S = %d (cell = S x S pixels),  K = %d" % (S, K))
    print()
    print("%-46s %-9s %-11s %-11s %-11s" %
          ("tile", "shape", "all_win", "usable", "informative"))
    print("-" * 92)
    for p in files:
        a = tifffile.imread(p)
        major, mixed, tot = coarse(a, S)
        n_all, n_u, n_i = windows_original(major, mixed, S, K)
        print("%-46s %-9s %-11d %-11d %-11d" %
              (os.path.basename(p)[:44], "%dx%d" % a.shape, n_all, n_u, n_i))
        # what a stride-1 sliding 2x2-cell window over the same grid gives
        H, W = major.shape
        expect_dense = (H - K + 1) * (W - K + 1)
        print("%-46s cell-grid %dx%d -> dense sliding windows would be %d" %
              ("", H, W, expect_dense))
        print("%-46s (H-K+1)*(W-K+1) = %d ;  K*K*(H-K+1)*(W-K+1) = %d" %
              ("", expect_dense, K * K * expect_dense))
        print()


if __name__ == "__main__":
    main()
