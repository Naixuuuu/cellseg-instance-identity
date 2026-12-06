"""Design A falsification, take 2 -- measured on the PREDICTION regime.

The first attempt was wrong. It measured the GT contact graph and concluded the
failure mode does not exist. But Design A acts on the model's PREDICTION graph:

  GT instances may be pixel-separated, yet a model can still emit false
  "same-instance" links. Those false links propagate through *predicted*
  connectivity, and a chain of them can collapse many instances into one object
  even though no two GT instances touch.

So the right question is: given a realistic error model on the prediction graph,
how many instances does a single false link cost, and how does that grow with the
false-link rate? That is what this script measures.

Error model (explicit, so it can be criticised):
  * start from the GT instance label map;
  * for each unordered pair of DISTINCT instances that are spatially close
    (minimum surface-to-surface distance <= d, computed on the instance set),
    declare it a "linkable pair";
  * the correct decision for every linkable pair is SEPARATE;
  * flip a fraction p of linkable pairs to MERGE (false positive);
  * compute connected components over the merged graph;
  * report the size distribution of the resulting components, i.e. how many GT
    instances collapse into a single predicted object.

d = 1 means diagonally/edge adjacent; larger d allows "near-miss" merges.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile
from scipy import ndimage as ndi

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\falsify_designA_v2.json"

S8 = ndi.generate_binary_structure(2, 2)
S4 = ndi.generate_binary_structure(2, 1)


def linkable_pairs(a: np.ndarray, radius: int):
    """Pairs of distinct labels whose pixels come within `radius` (chebyshev).

    Returned as an undirected edge list over instance indices.
    """
    labels = np.unique(a[a > 0])
    if labels.size < 2:
        return np.zeros((0, 2), dtype=np.int64), labels
    idx = {int(v): i for i, v in enumerate(labels)}

    st = ndi.iterate_structure(S8, radius)
    edges = set()
    # dilate each label and look at what it touches
    # doing this per-label is O(n_labels * image) -> for 5500 labels too slow.
    # Instead: dilate the whole label map with a grey dilation using a max
    # filter, which propagates the largest label; that mis-detects. So we use a
    # cheaper route: check co-occurrence of labels within a (2r+1)^2 window by
    # shifting.
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            x = a[max(0, -dr) : a.shape[0] - max(0, dr), max(0, -dc) : a.shape[1] - max(0, dc)]
            y = a[max(0, dr) : a.shape[0] - max(0, -dr), max(0, dc) : a.shape[1] - max(0, -dc)]
            m = (x > 0) & (y > 0) & (x != y)
            if not m.any():
                continue
            u = np.unique(np.stack([x[m], y[m]], axis=1), axis=0)
            for p, q in u.tolist():
                i, j = idx[int(p)], idx[int(q)]
                edges.add((i, j) if i < j else (j, i))
    return np.array(sorted(edges), dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64), labels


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


def component_stats(n: int, edges: np.ndarray):
    """Return (n_components, size distribution sorted desc)."""
    d = DSU(n)
    for e in edges:
        d.union(int(e[0]), int(e[1]))
    cnt = collections.Counter(d.find(i) for i in range(n))
    return len(cnt), sorted(cnt.values(), reverse=True)


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d" % len(files))
    rng = np.random.default_rng(0)

    RADII = [1, 2]
    RATES = [0.0, 0.01, 0.05, 0.10, 0.20]

    agg = collections.defaultdict(list)     # (radius, rate) -> list of dicts
    linkable_tot = collections.Counter()

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        for r in RADII:
            edges, labels = linkable_pairs(a, r)
            n = int(labels.size)
            linkable_tot[r] += len(edges)
            for rate in RATES:
                if rate == 0.0 or len(edges) == 0:
                    sel = edges
                else:
                    k = max(1, int(round(rate * len(edges))))
                    pick = rng.choice(len(edges), size=min(k, len(edges)), replace=False)
                    # start from a graph with NO edges (correct = all separate),
                    # then add the false merges
                    sel = edges[pick]
                ncomp, sizes = component_stats(n, sel)
                lost = n - ncomp
                agg[(r, rate)].append(
                    dict(n=n, n_edges=len(edges), n_false=len(sel), lost=lost,
                         lost_frac=lost / n if n else 0.0,
                         largest=sizes[0] if sizes else 0,
                         mean_size=float(np.mean(sizes)) if sizes else 0.0)
                )
        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    S = {"n_tiles": len(files), "linkable_pairs_total": {str(k): v for k, v in linkable_tot.items()}}
    table = {}
    for (r, rate), rows in sorted(agg.items()):
        lost = np.array([x["lost"] for x in rows], dtype=float)
        frac = np.array([x["lost_frac"] for x in rows], dtype=float)
        big = np.array([x["largest"] for x in rows], dtype=float)
        table["%d|%.2f" % (r, rate)] = {
            "median_instances_lost": float(np.median(lost)),
            "mean_instances_lost": float(lost.mean()),
            "total_instances_lost": int(lost.sum()),
            "median_lost_fraction": float(np.median(frac)),
            "median_largest_component": float(np.median(big)),
            "max_largest_component": int(big.max()),
            "tiles_with_any_loss": int((lost > 0).sum()),
        }
    S["grid"] = table

    print()
    print("=" * 96)
    print("FALSE-LINK PROPAGATION ON THE PREDICTION GRAPH")
    print("  radius = how close two instances must be to be 'linkable' (chebyshev)")
    print("  rate   = fraction of linkable pairs wrongly decided as MERGE")
    print("=" * 96)
    print("%-6s %-6s %-10s %-12s %-12s %-14s %-12s %-10s" % (
        "radius", "rate", "tiles_lost", "med_lost", "mean_lost", "med_lost_frac", "med_largest", "max_largest"))
    for key in sorted(table):
        r, rate = key.split("|")
        d = table[key]
        print("%-6s %-6s %-10d %-12.1f %-12.2f %-14.4f %-12.1f %-10d" % (
            r, rate, d["tiles_with_any_loss"], d["median_instances_lost"],
            d["mean_instances_lost"], d["median_lost_fraction"],
            d["median_largest_component"], d["max_largest_component"]))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
