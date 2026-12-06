"""Why is a structural pruning rule not enough?

motif pruning removes an edge only if the edge is in NO triangle. So its effect is
exactly zero whenever the error edges form only CHAINS (no triangles at all).

This script measures the local graph structure of the GT contact graphs (radius 2
linkable pairs): for each instance, how many triangles does it participate in, and
what is the local clustering coefficient. If most instances sit in chain-like
(acyclic) neighbourhoods, then a structure-only rule is blind there.

It also reports the earlier finding in this light: at 1% false-positive rate the
pruning removed ZERO edges, i.e. had no effect at all.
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
OUT = r"cellseg-plan/audit\analysis_graph_structure.json"

RADIUS = 2
MAX_TILES = 300


def linkable(a, radius):
    labels = np.unique(a[a > 0])
    n = int(labels.size)
    if n < 2:
        return np.zeros((0, 2), np.int64), n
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
    return (np.array(sorted(edges), np.int64) if edges else np.zeros((0, 2), np.int64)), n


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))[:MAX_TILES]
    print("tiles: %d  radius=%d" % (len(files), RADIUS))

    n_inst_total = 0
    deg_hist = collections.Counter()
    tri_hist = collections.Counter()
    iso = 0
    chain_only = 0     # degree>0 but triangles==0
    in_tri = 0
    cc_vals = []

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        edges, n = linkable(a, RADIUS)
        if n == 0:
            continue
        n_inst_total += n
        deg = np.zeros(n, np.int64)
        if len(edges):
            np.add.at(deg, edges[:, 0], 1)
            np.add.at(deg, edges[:, 1], 1)
        deg_hist.update(deg.tolist())
        iso += int((deg == 0).sum())

        if len(edges) == 0:
            tri_hist.update([0] * n)
            chain_only += int((deg > 0).sum())
            continue

        r, c = edges[:, 0], edges[:, 1]
        A = sparse.csr_matrix((np.ones(len(edges)), (r, c)), shape=(n, n))
        A = A + A.T
        common = (A @ A).tocsr()
        # number of triangles each vertex is in = (A^3)_ii / 2
        tri_per_vertex = np.asarray(common.multiply(A).sum(axis=1)).ravel() / 2.0
        tri_hist.update(tri_per_vertex.astype(int).tolist())
        in_tri += int((tri_per_vertex > 0).sum())
        chain_only += int(((deg > 0) & (tri_per_vertex == 0)).sum())
        # local clustering coefficient for vertices with deg >= 2
        m2 = deg >= 2
        if m2.any():
            possible = deg[m2] * (deg[m2] - 1) / 2.0
            cc_vals.extend((tri_per_vertex[m2] / possible).tolist())
        if fi % 50 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 92)
    print("LOCAL STRUCTURE OF THE GT CONTACT GRAPH")
    print("=" * 92)
    print("  instances examined            : %d" % n_inst_total)
    print("  isolated (degree 0)           : %d (%.2f%%)" % (iso, 100.0 * iso / n_inst_total))
    print("  have neighbours but 0 triangles: %d (%.2f%%)  <-- CHAIN-LIKE"
          % (chain_only, 100.0 * chain_only / n_inst_total))
    print("  in >=1 triangle               : %d (%.2f%%)" % (in_tri, 100.0 * in_tri / n_inst_total))
    print()
    print("  degree histogram (top 8):", deg_hist.most_common(8))
    print()
    tot = sum(tri_hist.values())
    print("  triangle-count per instance (share):")
    for k in sorted(tri_hist)[:8]:
        print("    in %2d triangles : %8d (%.3f%%)" % (k, tri_hist[k], 100.0 * tri_hist[k] / tot))
    if cc_vals:
        cc = np.array(cc_vals)
        print()
        print("  local clustering coefficient (degree>=2):")
        print("    mean %.4f   median %.4f   share == 0: %.3f%%" % (
            cc.mean(), np.median(cc), 100.0 * (cc == 0).mean()))

    print()
    print("=" * 92)
    print("WHAT THIS MEANS FOR A STRUCTURE-ONLY PRUNING RULE")
    print("=" * 92)
    print("  A rule that removes an edge iff it is in NO triangle can only act where")
    print("  triangles exist. Where the neighbourhood is a CHAIN, the rule has no")
    print("  signal at all, so its effect is exactly zero.")
    print()
    print("  Measured: at a 1%% false-positive rate the pruning removed 0 of 1575")
    print("  injected wrong links (see analysis_triangle_blindspot.json).")
    print("  -> a structure-only rule is SILENT in the low-error regime, which is")
    print("     precisely the regime a publishable model operates in.")

    S = dict(
        tiles=len(files), instances=int(n_inst_total),
        isolated=int(iso), chain_like=int(chain_only), in_triangle=int(in_tri),
        pct_isolated=100.0 * iso / n_inst_total,
        pct_chain_like=100.0 * chain_only / n_inst_total,
        pct_in_triangle=100.0 * in_tri / n_inst_total,
        triangle_hist={str(k): int(v) for k, v in sorted(tri_hist.items())[:12]},
        mean_degree=float(sum(k * v for k, v in deg_hist.items()) / sum(deg_hist.values())),
        mean_clustering=float(np.mean(cc_vals)) if cc_vals else None,
        share_zero_clustering=float((np.array(cc_vals) == 0).mean()) if cc_vals else None,
    )
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
