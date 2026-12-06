"""Cross-check by importing the ORIGINAL script's own coarse() and window logic.

Re-typesetting the original function introduced a bug, so this version imports it
instead. It prints, per tile:
  * the original script's all / usable / informative window counts at S=2, K=2
  * the cell-grid size and what a dense sliding window would give
  * the NEW scale sweep's counts at A=1, 2, 4 for comparison
"""
from __future__ import annotations

import glob
import importlib.util
import os

import numpy as np
import tifffile

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")

spec = importlib.util.spec_from_file_location(
    "orig", os.path.join(AUDIT, "analysis_informative_fixed.py"))
orig = importlib.util.module_from_spec(spec)
# stop the module from running its main loop on import
spec.loader.exec_module(orig)

print("imported original:  S = %s   K = %s" % (orig.S, orig.K))


def new_counts(lab, a):
    """The new aggregation + dense sliding window, returning the same triple."""
    H, W = lab.shape
    H2, W2 = H // a, W // a
    K = 2
    if H2 < K or W2 < K:
        return 0, 0, 0, H2, W2
    v = lab[: H2 * a, : W2 * a].astype(np.int64, copy=False)
    n_cells = H2 * W2
    cell = (np.arange(n_cells).reshape(H2, W2, 1, 1)
            .repeat(a, 2).repeat(a, 3).reshape(-1))
    vals = v.reshape(-1)
    maxl = int(v.max()) + 1
    cnt = np.bincount(cell * maxl + vals, minlength=n_cells * maxl).reshape(n_cells, maxl)
    cnt[:, 0] = 0
    nd = (cnt > 0).sum(1)
    major = cnt.argmax(1).reshape(H2, W2)
    mixed = (nd > 1).reshape(H2, W2)
    empty = (nd == 0).reshape(H2, W2)

    def stack(A):
        return np.stack([A[i:i + H2 - K + 1, j:j + W2 - K + 1]
                         for i in range(K) for j in range(K)], -1)

    Ms, Xs, Es = stack(major), stack(mixed), stack(empty)
    usable = ~(Es.any(-1) | Xs.any(-1))
    first = Ms[..., 0]
    diff = np.zeros_like(usable)
    for k in range(1, K * K):
        diff |= Ms[..., k] != first
    inf = usable & diff
    return int(usable.size), int(usable.sum()), int(inf.sum()), H2, W2


def main():
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))[:4]
    print()
    print("%-34s %-9s %-10s %-10s %-10s" %
          ("tile", "shape", "all_win", "usable", "inform"))
    print("-" * 78)
    for p in files:
        a = tifffile.imread(p)
        major, mixed, tot = orig.coarse(a, orig.S)

        # reproduce the original window enumeration exactly
        H, W = major.shape
        K = orig.K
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
        n_u = int(usable.sum())
        if n_u:
            mv = m[usable]
            srt = np.sort(mv, 1)
            nd = 1 + (srt[:, 1:] != srt[:, :-1]).sum(1)
            n_i = int((nd >= 2).sum())
        else:
            n_i = 0

        print("%-34s %-9s %-10d %-10d %-10d" %
              (os.path.basename(p)[:32], "%dx%d" % a.shape, n_all, n_u, n_i))
        print("   original cell grid: %dx%d   K=%d" % (H, W, K))
        c2 = new_counts(a, 2)
        c4 = new_counts(a, 4)
        print("   new  A=2 : all=%-9d usable=%-8d inf=%-8d grid %dx%d" %
              (c2[0], c2[1], c2[2], c2[3], c2[4]))
        print("   new  A=4 : all=%-9d usable=%-8d inf=%-8d grid %dx%d" %
              (c4[0], c4[1], c4[2], c4[3], c4[4]))
        print()


if __name__ == "__main__":
    main()
