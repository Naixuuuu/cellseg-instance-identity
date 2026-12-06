"""Would a DENSER subset give GFB enough learning signal?

GFB's problem on the full cohort: instances are pixel-separated, so a 2x2 window
rarely straddles two instances -> only 4.6% of windows carry information.

Hypothesis: on the DENSE tiles (mIF etc., foreground fraction up to 0.95) instances
must touch, so far more windows straddle a boundary. Test it by stratifying all
1,044 tiles by foreground fraction and reporting, per stratum:
  * informative window share (>=2 distinct instances in the window)
  * hard-ambiguous share (some cell has majority < 0.80)
  * number of informative windows available in absolute terms

Stride 2, window 2x2 cells (= 4x4 px coverage), which is the setting chosen earlier.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import pandas as pd
import tifffile

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")
CSV = os.path.join(AUDIT, "instance_audit.csv")
OUT = os.path.join(AUDIT, "analysis_dense_subset.json")

S = 2
K = 2


def coarse(a, s):
    h, w = a.shape
    H, W = h // s, w // s
    aa = a[: H * s, : W * s]
    rows = np.arange(H * s) // s
    cols = np.arange(W * s) // s
    cell = (rows[:, None] * W + cols[None, :]).ravel()
    lab = aa.ravel().astype(np.int64)
    keep = lab > 0
    n_cells = H * W
    if not keep.any():
        return None
    cid, lid = cell[keep], lab[keep]
    uq, cnt = np.unique(np.stack([cid, lid], axis=1), axis=0, return_counts=True)
    c, n = uq[:, 0], cnt
    major = np.zeros(n_cells, np.int64)
    tot = np.bincount(c, weights=n, minlength=n_cells)
    order = np.lexsort((-n, c))
    cs, ns = c[order], n[order]
    first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
    major[cs[first]] = 0     # placeholder
    # need the LABEL of the max, not the count
    lid_sorted = lid[order]
    major[cs[first]] = lid_sorted[first]
    share = np.zeros(n_cells)
    share[cs[first]] = ns[first] / np.maximum(tot[cs[first]], 1)
    mixed = np.bincount(c, minlength=n_cells) > 1
    return major.reshape(H, W), share.reshape(H, W), tot.reshape(H, W), mixed.reshape(H, W)


def main() -> None:
    df = pd.read_csv(CSV)
    fg = dict(zip(df["file"], df["fg_fraction"]))
    stain = dict(zip(df["file"], df["stain"]))

    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles on disk: %d" % len(files))

    # strata by foreground fraction
    edges = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01]
    strata = collections.defaultdict(lambda: collections.Counter())

    rows = []
    for fi, p in enumerate(files, 1):
        base = os.path.basename(p).split("__", 1)[-1]
        f = fg.get(base)
        if f is None:
            continue
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        r = coarse(a, S)
        if r is None:
            continue
        major, share, tot, mixed = r
        H, W = major.shape
        if H < K or W < K:
            continue
        idx = np.arange(H * W).reshape(H, W)
        wins = []
        for dr in range(K):
            for dc in range(K):
                wins.append(idx[dr : H - K + 1 + dr, dc : W - K + 1 + dc])
        wins = np.stack(wins, -1).reshape(-1, K * K)
        m = major.ravel()[wins]
        sh = share.ravel()[wins]
        valid = (m > 0).all(1)                      # all cells foreground
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        mv = m[valid]
        sv = sh[valid]
        srt = np.sort(mv, axis=1)
        ndist = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
        informative = int((ndist >= 2).sum())
        hard = int((sv < 0.80).any(axis=1).sum())

        b = int(np.digitize(f, edges) - 1)
        b = max(0, min(b, len(edges) - 2))
        key = "%.1f-%.1f" % (edges[b], edges[b + 1])
        st = strata[key]
        st["tiles"] += 1
        st["valid"] += n_valid
        st["informative"] += informative
        st["hard"] += hard
        rows.append(dict(file=base, stain=stain.get(base, "?"), fg=f,
                         n_valid=n_valid, informative=informative, hard=hard))

    print()
    print("=" * 104)
    print("INFORMATIVE WINDOW SHARE BY FOREGROUND-FRACTION STRATUM  (stride 2, window 2x2 cells)")
    print("=" * 104)
    print("%-12s %-8s %-14s %-16s %-16s %-18s %-16s" % (
        "fg stratum", "tiles", "valid windows", "informative", "informative_%", "hard_ambig_%", "informative_k"))
    S_ = {}
    for key in sorted(strata):
        st = strata[key]
        nv = st["valid"]
        if nv == 0:
            continue
        S_[key] = dict(tiles=st["tiles"], valid_windows=int(nv),
                       informative=int(st["informative"]),
                       informative_pct=100.0 * st["informative"] / nv,
                       hard_ambig_pct=100.0 * st["hard"] / nv)
        print("%-12s %-8d %-14d %-16d %-16.3f %-18.3f %-16.1f" % (
            key, st["tiles"], nv, st["informative"],
            100.0 * st["informative"] / nv,
            100.0 * st["hard"] / nv,
            st["informative"] / 1000.0))

    print()
    # focused comparison: dense only (fg >= 0.6)
    dense = [r for r in rows if r["fg"] >= 0.6]
    sparse = [r for r in rows if r["fg"] < 0.2]
    for name, sub in (("DENSE  (fg>=0.6)", dense), ("SPARSE (fg<0.2)", sparse)):
        if not sub:
            continue
        nv = sum(r["n_valid"] for r in sub)
        inf = sum(r["informative"] for r in sub)
        hd = sum(r["hard"] for r in sub)
        print("%-18s tiles=%4d  valid=%9d  informative=%8d (%.3f%%)  hard=%.3f%%" % (
            name, len(sub), nv, inf, 100.0 * inf / max(nv, 1), 100.0 * hd / max(nv, 1)))

    # per-stain
    print()
    print("per stain (all subsets of tiles):")
    per = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        v = per[r["stain"]]
        v[0] += 1; v[1] += r["n_valid"]; v[2] += r["informative"]; v[3] += r["hard"]
    for k, v in sorted(per.items(), key=lambda kv: -kv[1][2]):
        print("  %-18s tiles=%4d  valid=%9d  informative=%8d (%.3f%%)  hard=%.3f%%" % (
            k, v[0], v[1], v[2], 100.0 * v[2] / max(v[1], 1), 100.0 * v[3] / max(v[1], 1)))
        S_["stain_" + k] = dict(tiles=v[0], valid_windows=v[1], informative=v[2],
                                informative_pct=100.0 * v[2] / max(v[1], 1),
                                hard_ambig_pct=100.0 * v[3] / max(v[1], 1))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S_, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
