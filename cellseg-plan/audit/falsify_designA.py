"""Falsification experiment for Design A (local joint partition).

Three questions, answered on the full CellBinDB cohort (1,044 instance masks,
already on disk -- no network, no GPU):

  Q1  Do distinct instances actually touch?  Measure the cross-instance contact
      graph. This also supplies the evidence the earlier "zero-gap" inference
      was missing: the set equality  M = 1[Y>0]  alone does NOT prove contact.

  Q2  What does it COST to separate touching instances by deleting pixels?
      If plain connected-component labelling of the binary foreground is already
      enough (few instances lost), Design A's "keep the pixels" selling point is
      weak. If many instances are lost, the pixel budget is real.

  Q3  How much does ONE wrong same-instance decision amplify through
      transitivity?  Simulate: merge two currently-separate GT contact groups and
      measure how many GT instances collapse into one object.

No uint8 anywhere; labels are handled as int32.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re

import numpy as np
import openpyxl
import tifffile
from scipy import ndimage as ndi

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")
XLSX = os.path.join(AUDIT, "CellBinDB_Image_Archive.xlsx")
OUT_JSON = os.path.join(AUDIT, "falsify_designA_summary.json")
OUT_CSV = os.path.join(AUDIT, "falsify_designA_perimage.csv")

S4 = ndi.generate_binary_structure(2, 1)


def source_group(fn: str) -> str:
    m = re.match(r"^(.+?)-x\d+_y\d+_w\d+_h\d+$", fn)
    if m:
        return m.group(1)
    m = re.match(r"^(HH799999864GO_W8)_\d+_\d+$", fn)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)_image_\d+$", fn)
    if m:
        return m.group(1)
    return fn


def load_meta() -> dict:
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)["Sheet1"]
    out = {}
    for r in list(ws.iter_rows(values_only=True))[1:]:
        out[os.path.basename(str(r[3]).strip())] = {
            "stain": str(r[7]).strip(),
            "size": str(r[4]).strip(),
            "source_group": source_group(str(r[0]).strip()),
        }
    return out


def contact_graph(a: np.ndarray):
    """Unordered label pairs sharing a 4-neighbour edge, and the 4-adjacency
    edge-cut size between differently-labelled foreground pixels."""
    pairs = set()
    cut = 0
    for x, y in ((a[:, :-1], a[:, 1:]), (a[:-1, :], a[1:, :])):
        m = (x > 0) & (y > 0) & (x != y)
        if not m.any():
            continue
        cut += int(m.sum())
        u = np.unique(np.stack([x[m], y[m]], axis=1), axis=0)
        for p, q in u.tolist():
            pairs.add((p, q) if p < q else (q, p))
    return pairs, cut


class DSU:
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
        return rx != ry


def analyse(a: np.ndarray, rng: np.random.Generator, n_inject: int = 16):
    a = np.asarray(a).astype(np.int32, copy=False)
    fg = a > 0
    if not fg.any():
        return None
    labels = np.unique(a[fg])
    n_gt = int(labels.size)
    n_fg = int(fg.sum())
    if n_gt < 2:
        return None

    # ---------------- Q1: contact graph ----------------
    pairs, cut_edges = contact_graph(a)
    deg = collections.Counter()
    for p, q in pairs:
        deg[p] += 1
        deg[q] += 1
    n_isolated = n_gt - len(deg)
    max_deg = max(deg.values()) if deg else 0

    # contact groups = connected components of the GT contact graph
    idx = {int(v): i for i, v in enumerate(labels)}
    dsu = DSU(n_gt)
    for p, q in pairs:
        dsu.union(idx[p], idx[q])
    comp = collections.defaultdict(list)
    for i in range(n_gt):
        comp[dsu.find(i)].append(i)
    group_sizes = sorted((len(v) for v in comp.values()), reverse=True)

    # ---------------- Q2: cost of deleting pixels ----------------
    cc, n_cc = ndi.label(fg, structure=S4)
    # per CC, how many distinct GT labels does it contain?
    order = np.argsort(cc.ravel(), kind="stable")
    cc_flat = cc.ravel()[order]
    lab_flat = a.ravel()[order]
    bounds = np.searchsorted(cc_flat, np.arange(1, n_cc + 2))
    multi_px = 0
    for i in range(n_cc):
        seg = lab_flat[bounds[i] : bounds[i + 1]]
        seg = seg[seg > 0]
        if np.unique(seg).size > 1:
            multi_px += int(seg.size)
    merged_lost = n_gt - n_cc

    # ---------------- Q3: transitivity amplification ----------------
    # Merge two currently-separate contact groups -> how many GT instances
    # collapse into a single object?
    keys = list(comp)
    amp_smaller = []   # size of the smaller of the two groups
    amp_total = []     # size of the resulting merged group
    if len(keys) >= 2:
        k = min(n_inject, len(keys) * (len(keys) - 1) // 2)
        seen = set()
        tries = 0
        while len(seen) < k and tries < 20 * k + 20:
            tries += 1
            i, j = rng.choice(len(keys), size=2, replace=False)
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            s1, s2 = len(comp[keys[i]]), len(comp[keys[j]])
            amp_smaller.append(min(s1, s2))
            amp_total.append(s1 + s2)

    return dict(
        n_gt=n_gt,
        n_fg=n_fg,
        fg_fraction=n_fg / a.size,
        n_touch_pairs=len(pairs),
        n_isolated=n_isolated,
        max_neighbours=max_deg,
        cut_edge_pairs=cut_edges,
        cut_per_instance=cut_edges / n_gt,
        n_cc=n_cc,
        merged_lost=merged_lost,
        lost_fraction=merged_lost / n_gt,
        multi_cc_px_frac=multi_px / max(n_fg, 1),
        n_contact_groups=len(keys),
        largest_group=group_sizes[0] if group_sizes else 1,
        mean_group=float(np.mean(group_sizes)) if group_sizes else 1.0,
        amp_smaller_mean=float(np.mean(amp_smaller)) if amp_smaller else 0.0,
        amp_total_mean=float(np.mean(amp_total)) if amp_total else 0.0,
        amp_total_max=int(np.max(amp_total)) if amp_total else 0,
    )


def main() -> None:
    meta = load_meta()
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("instance masks on disk: %d" % len(files))
    rng = np.random.default_rng(0)

    rows = []
    for i, p in enumerate(files, 1):
        base = os.path.basename(p).split("__", 1)[-1]
        m = meta.get(base, {"stain": "?", "size": "?", "source_group": "?"})
        r = analyse(tifffile.imread(p), rng)
        if r is None:
            continue
        r.update(m)
        r["file"] = base
        rows.append(r)
        if i % 200 == 0 or i == len(files):
            print("  %d/%d" % (i, len(files)), flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def c(k):
        return np.array([r[k] for r in rows], dtype=float)

    S = {"n_tiles": len(rows), "total_gt_instances": int(c("n_gt").sum())}
    S["Q1_contact"] = {
        "tiles_with_any_contact": int((c("n_touch_pairs") > 0).sum()),
        "tiles_fraction_with_contact": float((c("n_touch_pairs") > 0).mean()),
        "total_touch_pairs": int(c("n_touch_pairs").sum()),
        "median_touch_pairs": float(np.median(c("n_touch_pairs"))),
        "median_isolated_instances": float(np.median(c("n_isolated"))),
        "median_max_neighbours": float(np.median(c("max_neighbours"))),
        "max_neighbours_observed": int(c("max_neighbours").max()),
        "median_contact_groups": float(np.median(c("n_contact_groups"))),
        "median_largest_group": float(np.median(c("largest_group"))),
        "max_largest_group": int(c("largest_group").max()),
        "mean_group_size": float(np.mean(c("mean_group"))),
    }
    S["Q2_cost"] = {
        "median_cut_edge_pairs_per_instance": float(np.median(c("cut_per_instance"))),
        "total_cut_edge_pairs": int(c("cut_edge_pairs").sum()),
        "tiles_where_cc_loses_instances": int((c("merged_lost") > 0).sum()),
        "tiles_fraction_where_cc_loses": float((c("merged_lost") > 0).mean()),
        "total_instances_cc_cannot_represent": int(c("merged_lost").sum()),
        "median_lost_fraction": float(np.median(c("lost_fraction"))),
        "max_lost_fraction": float(c("lost_fraction").max()),
        "median_foreground_frac_in_multi_instance_cc": float(np.median(c("multi_cc_px_frac"))),
    }
    S["Q3_transitivity"] = {
        "mean_amplification_smaller_group": float(np.mean(c("amp_smaller_mean"))),
        "mean_amplification_merged_group": float(np.mean(c("amp_total_mean"))),
        "max_amplification_merged_group": int(c("amp_total_max").max()),
    }
    per = {}
    for st in sorted({r["stain"] for r in rows}):
        sub = [r for r in rows if r["stain"] == st]
        per[st] = {
            "n_tiles": len(sub),
            "median_touch_pairs": float(np.median([r["n_touch_pairs"] for r in sub])),
            "median_largest_group": float(np.median([r["largest_group"] for r in sub])),
            "tiles_cc_loses": int(sum(1 for r in sub if r["merged_lost"] > 0)),
            "total_merged_lost": int(sum(r["merged_lost"] for r in sub)),
            "median_lost_fraction": float(np.median([r["lost_fraction"] for r in sub])),
        }
    S["per_stain"] = per

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)

    for title, key in (
        ("Q1  DO INSTANCES ACTUALLY TOUCH?", "Q1_contact"),
        ("Q2  COST OF SEPARATING BY DELETING PIXELS", "Q2_cost"),
        ("Q3  TRANSITIVITY AMPLIFICATION OF ONE WRONG MERGE", "Q3_transitivity"),
    ):
        print()
        print("=" * 74)
        print(title)
        print("=" * 74)
        for k, v in S[key].items():
            print("  %-46s %s" % (k, v))
    print()
    print("=" * 74)
    print("PER STAIN")
    print("=" * 74)
    for st, d in S["per_stain"].items():
        print("  %-18s %s" % (st, d))
    print()
    print("wrote %s\nwrote %s" % (OUT_JSON, OUT_CSV))


if __name__ == "__main__":
    main()
