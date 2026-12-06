"""DEFINITIVE informative-window measurement (fixes an earlier bug).

Bug fixed
---------
Earlier scripts marked a window "valid" if none of its cells was EMPTY. They did
not exclude windows containing a MIXED cell (a coarse cell whose pixels belong to
more than one instance). But if any cell of the window mixes instances, the
window's partition has no well-defined ground truth -- the question "how are
these 4 cells grouped" is ill-posed. Those windows must be excluded, not counted
as "all same instance".

Correct criteria for a window to be USABLE:
  * every cell is fully inside the foreground
  * no cell mixes instances
  * then the label is well defined, and "informative" = >= 2 distinct instances

Reported both ways (share of ALL windows, and share of USABLE windows) because
the two differ a lot and only the second one is the learning signal.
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
OUT = os.path.join(AUDIT, "analysis_informative_fixed.json")

S, K = 2, 2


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
    cid, lid = cell[keep], lab[keep]
    uq, cnt = np.unique(np.stack([cid, lid], axis=1), axis=0, return_counts=True)
    c, n = uq[:, 0], cnt
    major = np.zeros(n_cells, np.int64)
    tot = np.bincount(c, weights=n, minlength=n_cells)
    order = np.lexsort((-n, c))
    cs = c[order]
    lid_sorted = lid[order]
    first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
    major[cs[first]] = lid_sorted[first]
    mixed = np.bincount(c, minlength=n_cells) > 1
    return major.reshape(H, W), mixed.reshape(H, W), tot.reshape(H, W)


def main() -> None:
    df = pd.read_csv(CSV)
    fg_of = dict(zip(df["file"], df["fg_fraction"]))
    stain_of = dict(zip(df["file"], df["stain"]))
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))

    edges = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01]
    strat = collections.defaultdict(lambda: collections.Counter())
    per_stain = collections.defaultdict(lambda: collections.Counter())
    overall = collections.Counter()
    rows = []

    for fi, p in enumerate(files, 1):
        base = os.path.basename(p).split("__", 1)[-1]
        f = fg_of.get(base)
        if f is None:
            continue
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        major, mixed, tot = coarse(a, S)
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
        mx = mixed.ravel()[wins]
        n_all = len(m)
        usable = (m > 0).all(1) & (~mx).all(1)          # <-- the corrected filter
        n_usable = int(usable.sum())
        if n_usable == 0:
            continue
        mv = m[usable]
        srt = np.sort(mv, axis=1)
        ndist = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
        inf = int((ndist >= 2).sum())

        b = max(0, min(int(np.digitize(f, edges) - 1), len(edges) - 2))
        key = "%.1f-%.1f" % (edges[b], edges[b + 1])
        st = strat[key]
        st["tiles"] += 1; st["all"] += n_all; st["usable"] += n_usable; st["inf"] += inf
        ps = per_stain[stain_of.get(base, "?")]
        ps["tiles"] += 1; ps["all"] += n_all; ps["usable"] += n_usable; ps["inf"] += inf
        overall["tiles"] += 1; overall["all"] += n_all; overall["usable"] += n_usable; overall["inf"] += inf
        rows.append(dict(file=base, fg=f, stain=stain_of.get(base, "?"),
                         n_all=n_all, n_usable=n_usable, n_inf=inf))
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 108)
    print("CORRECTED: informative windows  (stride 2, 2x2 cells = 4x4 px; mixed cells excluded)")
    print("=" * 108)
    print("%-12s %-7s %-13s %-13s %-15s %-19s %-16s" % (
        "fg stratum", "tiles", "all windows", "usable", "usable_%", "informative_of_usable", "informative_of_all"))
    out = {}
    for key in sorted(strat):
        st = strat[key]
        a_, u_, i_ = st["all"], st["usable"], st["inf"]
        out[key] = dict(tiles=st["tiles"], all_windows=int(a_), usable=int(u_),
                        informative=int(i_),
                        usable_pct=100.0 * u_ / max(a_, 1),
                        informative_pct_of_usable=100.0 * i_ / max(u_, 1),
                        informative_pct_of_all=100.0 * i_ / max(a_, 1))
        print("%-12s %-7d %-13d %-13d %-15.2f %-19.4f %-16.4f" % (
            key, st["tiles"], a_, u_, 100.0 * u_ / max(a_, 1),
            100.0 * i_ / max(u_, 1), 100.0 * i_ / max(a_, 1)))
    print("-" * 108)
    A_, U_, I_ = overall["all"], overall["usable"], overall["inf"]
    print("%-12s %-7d %-13d %-13d %-15.2f %-19.4f %-16.4f" % (
        "ALL", overall["tiles"], A_, U_, 100.0 * U_ / A_, 100.0 * I_ / U_, 100.0 * I_ / A_))
    out["ALL"] = dict(tiles=overall["tiles"], all_windows=int(A_), usable=int(U_),
                      informative=int(I_), usable_pct=100.0 * U_ / A_,
                      informative_pct_of_usable=100.0 * I_ / U_,
                      informative_pct_of_all=100.0 * I_ / A_)
    print()
    print("per stain:")
    for k, st in sorted(per_stain.items(), key=lambda kv: -kv[1]["inf"]):
        a_, u_, i_ = st["all"], st["usable"], st["inf"]
        print("  %-18s tiles=%4d  all=%9d  usable=%9d (%.2f%%)  informative=%8d (%.3f%% of all)" % (
            k, st["tiles"], a_, u_, 100.0 * u_ / a_, i_, 100.0 * i_ / max(a_, 1)))
        out["stain_" + k] = dict(tiles=st["tiles"], all_windows=int(a_), usable=int(u_),
                                 informative=int(i_),
                                 informative_pct_of_all=100.0 * i_ / max(a_, 1))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
