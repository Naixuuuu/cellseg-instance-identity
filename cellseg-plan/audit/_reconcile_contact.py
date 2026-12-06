"""Reconcile two apparently conflicting measurements.

  (a) instance_audit.py reported 232 tiles with diagonal contact and
      n_labels - n_inst_8conn = 6448 instances merged.
  (b) falsify_designA.py reports only 1 tile where two distinct instances share a
      4-neighbour edge.

These measure different things. This script computes BOTH on every tile and
prints them side by side, plus the quantity that actually matters for the
official evaluator (what connected-component labelling of the binary foreground
would do).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import tifffile
from scipy import ndimage as ndi

INST = r"cellseg-plan/audit\instances"
S4 = ndi.generate_binary_structure(2, 1)
S8 = ndi.generate_binary_structure(2, 2)

rows = []
for p in sorted(glob.glob(os.path.join(INST, "*.tif"))):
    base = os.path.basename(p).split("__", 1)[-1]
    a = tifffile.imread(p).astype(np.int32, copy=False)
    fg = a > 0
    if not fg.any():
        continue
    n_lab = int(np.unique(a[fg]).size)

    # (a) diagonal-only contact: labels merged by 8-conn but not by 4-conn
    _, n_inst8 = ndi.label(a, structure=S8)
    _, n_inst4 = ndi.label(a, structure=S4)
    merged_by_8 = n_lab - n_inst8
    diag_pairs = n_inst4 - n_inst8

    # (b) 4-neighbour edge contact between distinct labels
    edge_pairs = 0
    touch = 0
    for x, y in ((a[:, :-1], a[:, 1:]), (a[:-1, :], a[1:, :])):
        m = (x > 0) & (y > 0) & (x != y)
        touch += int(m.sum())
        if m.any():
            edge_pairs += int(np.unique(np.stack([x[m], y[m]], axis=1), axis=0).shape[0])

    # (c) what CC labelling of the binary foreground sees
    cc, n_cc = ndi.label(fg, structure=S4)
    lost = n_lab - n_cc

    rows.append(dict(file=base, n_lab=n_lab, n_inst4=n_inst4, n_inst8=n_inst8,
                     merged_by_8=merged_by_8, diag_pairs=diag_pairs,
                     edge_touch_px=touch, edge_pairs=edge_pairs,
                     n_cc=n_cc, cc_lost=lost))

tot = lambda k: int(sum(r[k] for r in rows))
print("tiles: %d" % len(rows))
print()
print("%-58s %s" % ("metric", "value"))
print("-" * 74)
print("%-58s %d" % ("(a) tiles with merged_by_8 > 0", sum(1 for r in rows if r["merged_by_8"] > 0)))
print("%-58s %d" % ("(a) total merged_by_8 (labels - 8conn objects)", tot("merged_by_8")))
print("%-58s %d" % ("(a) tiles with diag_pairs > 0 (8conn fewer objects than 4conn)", sum(1 for r in rows if r["diag_pairs"] > 0)))
print("%-58s %d" % ("(b) tiles with edge-sharing distinct labels", sum(1 for r in rows if r["edge_pairs"] > 0)))
print("%-58s %d" % ("(b) total edge-sharing label pairs", tot("edge_pairs")))
print("%-58s %d" % ("(b) total edge-sharing pixel adjacencies", tot("edge_touch_px")))
print("%-58s %d" % ("(c) tiles where CC labelling loses instances", sum(1 for r in rows if r["cc_lost"] > 0)))
print("%-58s %d" % ("(c) total instances CC labelling cannot represent", tot("cc_lost")))
print()
print("Interpretation note:")
print("  merged_by_8 counts labels that fall in the same 8-connected object; when an")
print("  instance is a single connected blob with >=1 background pixel between it and")
print("  its neighbours, it stays its own object even under 8-connectivity. So a large")
print("  merged_by_8 means some instances are packed with nothing but diagonal separation.")
print()
print("top 10 tiles by merged_by_8:")
print("%-58s %8s %8s %8s %8s" % ("file", "n_lab", "n_inst4", "n_inst8", "cc_lost"))
for r in sorted(rows, key=lambda r: -r["merged_by_8"])[:10]:
    print("%-58s %8d %8d %8d %8d" % (r["file"][:58], r["n_lab"], r["n_inst4"], r["n_inst8"], r["cc_lost"]))
print()
print("top 10 tiles by edge-sharing label pairs:")
print("%-58s %8s %8s %8s" % ("file", "n_lab", "edge_pairs", "edge_touch_px"))
for r in sorted(rows, key=lambda r: -r["edge_pairs"])[:10]:
    print("%-58s %8d %8d %8d" % (r["file"][:58], r["n_lab"], r["edge_pairs"], r["edge_touch_px"]))
