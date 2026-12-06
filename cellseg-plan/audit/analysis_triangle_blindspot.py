"""Does the motif-pruning baseline fail on cases the joint partition could fix?

motif pruning keeps an edge iff it participates in >=1 triangle. Its blind spot is
a CLOSED TRIANGLE OF FALSE EDGES: three mutually adjacent instances whose three
pairwise links are all wrong. In such a triangle every edge is "supported", so
pruning keeps all of them, while a joint-partition model could in principle
reject them on feature evidence.

This script measures, per tile and per injection rate:
  * how many false edges participate in >= 1 triangle  (i.e. survive pruning)
  * how many CLOSED TRIANGLES consist entirely of false edges  (the blind spot)
  * and how much of the remaining damage those account for

Everything is a simulation on GT-derived instance graphs. No model is trained.
"""
from __future__ import annotations

import collections
import glob
import itertools
import json
import os

import numpy as np
import tifffile
from scipy import sparse

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_triangle_blindspot.json"

RADIUS = 2
RATES = [0.01, 0.05, 0.10, 0.20]


def linkable_pairs(a, radius):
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


def triangle_count(n, edges):
    if len(edges) == 0:
        return np.zeros(0, np.int64)
    r, c = edges[:, 0], edges[:, 1]
    A = sparse.csr_matrix((np.ones(len(edges)), (r, c)), shape=(n, n))
    A = A + A.T
    common = (A @ A).tocsr()
    return np.asarray(common[r, c]).ravel().astype(np.int64)


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d  radius=%d" % (len(files), RADIUS))
    rng = np.random.default_rng(0)

    acc = collections.defaultdict(lambda: collections.defaultdict(float))
    per_tile_worst = []

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        edges, labels = linkable_pairs(a, RADIUS)
        n = int(labels.size)
        if n < 3 or len(edges) == 0:
            continue
        for rate in RATES:
            k = max(1, int(round(rate * len(edges))))
            pick = rng.choice(len(edges), size=min(k, len(edges)), replace=False)
            false_edges = edges[pick]

            t = triangle_count(n, false_edges)
            in_tri = int((t >= 1).sum())
            acc[rate]["false_edges"] += len(false_edges)
            acc[rate]["false_edges_in_triangle"] += in_tri
            acc[rate]["tiles"] += 1

            # blind spot: count of maximal cliques of size>=3 formed entirely by
            # false edges -- enumerate triangles among the false-edge subgraph
            if len(false_edges) >= 3:
                adj = collections.defaultdict(set)
                for u, v in false_edges.tolist():
                    adj[u].add(v)
                    adj[v].add(u)
                tri = 0
                seen = set()
                for u in adj:
                    for v in adj[u]:
                        if v <= u:
                            continue
                        for w in adj[u] & adj[v]:
                            if w <= v:
                                continue
                            key = (u, v, w)
                            if key not in seen:
                                seen.add(key)
                                tri += 1
                acc[rate]["closed_false_triangles"] += tri
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    S = {"radius": RADIUS, "rates": {}}
    print()
    print("=" * 92)
    print("MOTIF-PRUNING BLIND SPOT: closed triangles made entirely of false edges")
    print("=" * 92)
    print("%-8s %-14s %-18s %-14s %-16s %-14s" % (
        "rate", "false_edges", "in>=1 triangle", "survive_%", "closed_false_tri", "blindspot_%"))
    for rate in RATES:
        d = acc[rate]
        fe = d["false_edges"]
        it = d["false_edges_in_triangle"]
        ct = d["closed_false_triangles"]
        S["rates"]["%.2f" % rate] = {
            "false_edges": int(fe),
            "false_edges_in_triangle": int(it),
            "survive_pruning_pct": 100.0 * it / fe if fe else 0.0,
            "closed_false_triangles": int(ct),
            "tiles": int(d["tiles"]),
            "closed_tri_per_tile": ct / d["tiles"] if d["tiles"] else 0.0,
        }
        print("%-8.2f %-14d %-18d %-14.2f %-16d %-14.2f" % (
            rate, fe, it, 100.0 * it / fe if fe else 0.0, ct,
            100.0 * it / fe if fe else 0.0))
    print()
    print("Interpretation:")
    print("  survive_%      = share of false edges that motif pruning KEEPS")
    print("                   (they sit in >=1 triangle, so pruning sees 'support')")
    print("  closed_false_tri = number of triangles whose three edges are ALL wrong")
    print("                   -> these are exactly the configurations where a")
    print("                      structure-only rule has no evidence to reject them")
    print("                      but a feature-based model could.")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
