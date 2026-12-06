"""Would a BIGGER window or a DEEPER (downsampled) window make the joint-partition
target informative?

Motivation: at full resolution, 99.96% of all-foreground 2x2 windows contain a
single instance, so the 15-class target is near-constant. Two fixes to test:

  (a) enlarge the window (3x3, 4x4, ...) at full resolution
  (b) keep the 2x2 window but place it on a DOWNSAMPLED grid, i.e. at depth:
      one "cell" of a stride-s feature map covers an s x s pixel block

For each setting we report, over all tiles:
  * share of windows whose cells are ALL the same instance      (degenerate: too easy)
  * share with >=2 distinct instances                            (informative)
  * share where at least one cell MIXES instances                (ambiguous target)
  * mean number of distinct instances per window

A cell's instance is defined as the majority instance among its pixels; a cell is
"mixed" when it contains pixels of >1 instance.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_window_scale.json"


def cell_labels(a: np.ndarray, s: int):
    """For a stride-s grid, return per-cell (majority_label, is_mixed, is_empty).

    Implemented by a joint histogram of (cell_index, instance_label) so it is
    O(pixels), not O(cells * labels).
    """
    h, w = a.shape
    H, W = h // s, w // s
    if H == 0 or W == 0:
        return None
    aa = a[: H * s, : W * s]
    rows = np.arange(H * s) // s
    cols = np.arange(W * s) // s
    cell = (rows[:, None] * W + cols[None, :]).ravel()
    lab = aa.ravel().astype(np.int64)
    keep = lab > 0
    if not keep.any():
        return None
    pairs = np.stack([cell[keep], lab[keep]], axis=1)
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)
    cid, lid, cnt = uniq[:, 0], uniq[:, 1], counts

    n_cells = H * W
    major = np.zeros(n_cells, dtype=np.int64)
    best = np.zeros(n_cells, dtype=np.int64)
    nlab = np.zeros(n_cells, dtype=np.int64)
    tot = np.zeros(n_cells, dtype=np.int64)
    # accumulate: for each cell keep the label with the largest count
    order = np.lexsort((-cnt, cid))
    cid_s, lid_s, cnt_s = cid[order], lid[order], cnt[order]
    first = np.ones(len(cid_s), dtype=bool)
    first[1:] = cid_s[1:] != cid_s[:-1]
    major[cid_s[first]] = lid_s[first]
    best[cid_s[first]] = cnt_s[first]
    np.add.at(nlab, cid, 1)
    np.add.at(tot, cid, cnt)
    mixed = nlab > 1
    empty = tot == 0
    return major, mixed, empty, n_cells


def window_stats(major, mixed, empty, H, W, k):
    """k x k windows over the coarse grid. Returns counters."""
    if H < k or W < k:
        return None
    # collect the k*k cells of each window: (H-k+1)*(W-k+1) windows
    idx = np.arange(H * W).reshape(H, W)
    wins = []
    for dr in range(k):
        for dc in range(k):
            wins.append(idx[dr : H - k + 1 + dr, dc : W - k + 1 + dc])
    wins = np.stack(wins, axis=-1).reshape(-1, k * k)          # (n_win, k*k)
    m = major[wins]
    mx = mixed[wins]
    em = empty[wins]

    n_win = m.shape[0]
    valid = ~em.any(axis=1)                                     # no empty cell
    nvalid = int(valid.sum())
    if nvalid == 0:
        return dict(n_win=n_win, n_valid=0)

    mv = m[valid]
    # distinct instance count per window
    srt = np.sort(mv, axis=1)
    ndist = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
    amb = mx[valid].any(axis=1)

    return dict(
        n_win=n_win,
        n_valid=nvalid,
        all_same=int((ndist == 1).sum()),
        two_plus=int((ndist >= 2).sum()),
        ambiguous=int(amb.sum()),
        ndist_mean=float(ndist.mean()),
        ndist_max=int(ndist.max()),
    )


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d" % len(files))

    settings = []
    for s in (1, 2, 4, 8, 16):
        for k in (2, 3, 4):
            settings.append((s, k))

    agg = {st: collections.Counter() for st in settings}

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        for s, k in settings:
            r = cell_labels(a, s)
            if r is None:
                continue
            major, mixed, empty, n_cells = r
            h, w = a.shape
            H, W = h // s, w // s
            st = window_stats(major, mixed, empty, H, W, k)
            if st is None or st["n_valid"] == 0:
                continue
            c = agg[(s, k)]
            c["n_win"] += st["n_win"]
            c["n_valid"] += st["n_valid"]
            c["all_same"] += st["all_same"]
            c["two_plus"] += st["two_plus"]
            c["ambiguous"] += st["ambiguous"]
            c["ndist_sum"] += st["ndist_mean"] * st["n_valid"]
            c["ndist_max"] = max(c["ndist_max"], st["ndist_max"])
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 112)
    print("WOULD A BIGGER / DEEPER WINDOW HELP?")
    print("  s = stride (one grid cell covers s x s pixels)   k = window size in cells")
    print("=" * 112)
    print("%-6s %-6s %-8s %-14s %-14s %-14s %-12s %-10s" % (
        "s", "k", "cover", "valid_windows", "all_same_%", "two_plus_%", "ambig_%", "mean_ndist"))
    S = {}
    for s, k in settings:
        c = agg[(s, k)]
        if c["n_valid"] == 0:
            continue
        nv = c["n_valid"]
        S["s%d_k%d" % (s, k)] = {
            "stride": s, "k": k, "coverage_px": s * k,
            "n_valid_windows": int(nv),
            "all_same_pct": 100.0 * c["all_same"] / nv,
            "two_plus_pct": 100.0 * c["two_plus"] / nv,
            "ambiguous_pct": 100.0 * c["ambiguous"] / nv,
            "mean_distinct_instances": c["ndist_sum"] / nv,
            "max_distinct": int(c["ndist_max"]),
        }
        print("%-6d %-6d %-8s %-14d %-14.3f %-14.3f %-12.3f %-10.3f" % (
            s, k, "%dx%d px" % (s * k, s * k), nv,
            100.0 * c["all_same"] / nv,
            100.0 * c["two_plus"] / nv,
            100.0 * c["ambiguous"] / nv,
            c["ndist_sum"] / nv))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("Reading:")
    print("  all_same_%   = share of windows where every cell is the SAME instance")
    print("                 (high = target is degenerate, head learns a constant)")
    print("  two_plus_%   = share with >= 2 distinct instances (the informative cases)")
    print("  ambig_%      = share where some cell MIXES instances (target ill-defined)")
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
