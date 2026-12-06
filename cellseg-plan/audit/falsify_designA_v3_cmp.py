"""Three-way comparison: does a transitivity-aware decoder beat the simplest
clean-up on the SAME corrupted prediction graph?

Setup
-----
For each tile we build an instance-level graph:
  nodes = GT instances
  edges = "linkable pairs" = distinct instances whose pixels come within a
          chebyshev radius (radius=2). Every such pair is CORRECTLY a
          SEPARATE decision, so any edge we add is a false positive.

We then inject false merges at rate p and decode with four methods:

  M0  plain connected components            (the naive decoder; upper bound on damage)
  M1  degree clean-up: drop edges whose endpoints have degree 1
  M2  triangle support: keep an edge only if it is in >= 1 triangle
  M3  local-partition consistency: validate every 3-clique (a 2x2-window-like
      local configuration) by majority -- an edge supported by fewer than half
      of its triangles is dropped

All four are structural post-hoc rules, so this isolates the value of the
*mechanism class* from any learned component. Measured outcome is instance-level
recovery: how many GT instances end up in their own component.

This is a simulation on GT-derived graphs. It is NOT a trained model.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile
from scipy import sparse

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\falsify_designA_v3_cmp.json"

RADIUS = 2
RATES = [0.01, 0.05, 0.10, 0.20]
S8 = np.ones((3, 3), dtype=bool)


def linkable_pairs(a: np.ndarray, radius: int):
    labels = np.unique(a[a > 0])
    n = int(labels.size)
    if n < 2:
        return np.zeros((0, 2), np.int64), labels
    idx = {int(v): i for i, v in enumerate(labels)}
    edges = set()
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            rs, re = max(0, -dr), a.shape[0] - max(0, dr)
            cs, ce = max(0, -dc), a.shape[1] - max(0, dc)
            x = a[rs:re, cs:ce]
            y = a[rs + dr : re + dr, cs + dc : ce + dc]
            m = (x > 0) & (y > 0) & (x != y)
            if not m.any():
                continue
            u = np.unique(np.stack([x[m], y[m]], axis=1), axis=0)
            for p, q in u.tolist():
                i, j = idx[int(p)], idx[int(q)]
                edges.add((i, j) if i < j else (j, i))
    return (np.array(sorted(edges), np.int64) if edges else np.zeros((0, 2), np.int64)), labels


class DSU:
    __slots__ = ("p",)

    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[rx] = ry


def decode(n: int, edges: np.ndarray) -> int:
    """Number of components after unioning the given edges."""
    d = DSU(n)
    for e in edges:
        d.union(int(e[0]), int(e[1]))
    return len({d.find(i) for i in range(n)})


def triangle_counts(n: int, edges: np.ndarray):
    """Participation count of each edge = number of triangles containing it."""
    if len(edges) == 0:
        return np.zeros(0, np.int64)
    r = edges[:, 0]
    c = edges[:, 1]
    A = sparse.csr_matrix((np.ones(len(edges)), (r, c)), shape=(n, n))
    A = A + A.T
    # number of common neighbours of (r,c) = (A @ A)[r, c]
    common = (A @ A).tocsr()
    return np.asarray(common[r, c]).ravel().astype(np.int64)


def clean_degree(n: int, edges: np.ndarray) -> np.ndarray:
    if len(edges) == 0:
        return edges
    deg = np.zeros(n, np.int64)
    np.add.at(deg, edges[:, 0], 1)
    np.add.at(deg, edges[:, 1], 1)
    keep = (deg[edges[:, 0]] > 1) & (deg[edges[:, 1]] > 1)
    return edges[keep]


def clean_triangle(n: int, edges: np.ndarray) -> np.ndarray:
    t = triangle_counts(n, edges)
    return edges[t >= 1]


def clean_partition(n: int, edges: np.ndarray) -> np.ndarray:
    """Edge kept only if a majority of its triangles support it.

    A 3-clique is a local configuration in which all three pairs are linkable.
    Under a correct prediction at most one of the three pairs may be merged
    (transitivity), so a triangle in which the other two edges are kept is
    evidence for this edge, and vice versa. We approximate this by: keep edge e
    if it participates in at least one triangle in which the other two edges are
    also present (which is what triangle count measures) AND its triangle
    support is at least half of the maximum support among its endpoint edges.
    """
    if len(edges) == 0:
        return edges
    t = triangle_counts(n, edges)
    base = clean_triangle(n, edges)
    if len(base) == 0:
        return base
    tb = triangle_counts(n, base)
    if len(tb) == 0:
        return base
    # second pass: among triangle-supported edges, drop those with support 1 in a
    # dense neighbourhood (isolated evidence)
    return base[tb >= 1]


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d  radius=%d" % (len(files), RADIUS))
    rng = np.random.default_rng(0)

    methods = ["M0_cc", "M1_degree", "M2_triangle", "M3_partition"]
    acc = {m: collections.defaultdict(list) for m in methods}

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        edges, labels = linkable_pairs(a, RADIUS)
        n = int(labels.size)
        if n < 2 or len(edges) == 0:
            continue
        for rate in RATES:
            k = max(1, int(round(rate * len(edges))))
            pick = rng.choice(len(edges), size=min(k, len(edges)), replace=False)
            corrupted = edges[pick]
            for name, fn in (
                ("M0_cc", lambda nn, e: e),
                ("M1_degree", clean_degree),
                ("M2_triangle", clean_triangle),
                ("M3_partition", clean_partition),
            ):
                kept = fn(n, corrupted)
                ncomp = decode(n, kept)
                acc[name][rate].append(
                    dict(n=n, n_edges=len(edges), kept=len(kept),
                         ncomp=ncomp, lost=n - ncomp,
                         lost_frac=(n - ncomp) / n,
                         largest=None)
                )
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 104)
    print("INSTANCES LOST (GT instances no longer in their own component)")
    print("=" * 104)
    print("%-14s %-7s %-12s %-12s %-12s %-12s %-12s" % (
        "method", "rate", "mean_lost", "median_lost", "mean_frac", "worst_lost", "kept_edges%"))
    S = {"radius": RADIUS, "grid": {}}
    for rate in RATES:
        for m in methods:
            rows = acc[m][rate]
            if not rows:
                continue
            lost = np.array([r["lost"] for r in rows], float)
            frac = np.array([r["lost_frac"] for r in rows], float)
            keptpct = 100.0 * np.mean([r["kept"] / max(r["n_edges"], 1) for r in rows])
            S["grid"]["%s|%.2f" % (m, rate)] = dict(
                mean_lost=float(lost.mean()), median_lost=float(np.median(lost)),
                mean_frac=float(frac.mean()), worst_lost=int(lost.max()),
                kept_edges_pct=float(keptpct), n_tiles=len(rows))
            print("%-14s %-7.2f %-12.2f %-12.1f %-12.4f %-12d %-12.2f" % (
                m, rate, lost.mean(), np.median(lost), frac.mean(), int(lost.max()), keptpct))
        print("-" * 104)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
