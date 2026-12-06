"""Compare per-object size statistics across CellBinDB stain folders.

Motivation: CellBinDB annotates "cells or nuclei" depending on the image. If the
per-object area distributions differ sharply between stain folders, the mixed
target is a real, measurable heterogeneity a single model must absorb. If they
are similar, the "cell vs nucleus" module idea has no empirical basis.
"""
import glob
import json
import os

import numpy as np
import tifffile

D = r"cellseg-plan/audit\real_masks"
CD = r"cellseg-plan/audit\zip_cd.json"
entries = json.load(open(CD, encoding="utf-8"))
stain_of = {}
for e in entries:
    parts = e["name"].split("/")
    if len(parts) >= 3 and parts[0] == "CellBinDB":
        stain_of[os.path.basename(e["name"])] = parts[1]

print("%-14s %-52s %-8s %-6s %-9s %-9s %-9s %-8s" % (
    "stain", "file", "tile", "n_obj", "area_p25", "area_med", "area_p75", "fg_frac"))
print("-" * 130)
rows = []
for p in sorted(glob.glob(os.path.join(D, "*-instancemask.tif"))):
    b = os.path.basename(p)
    st = stain_of.get(b, "?")
    a = tifffile.imread(p)
    labels, counts = np.unique(a[a > 0], return_counts=True)
    if len(counts) == 0:
        continue
    med = float(np.median(counts))
    p25 = float(np.percentile(counts, 25))
    p75 = float(np.percentile(counts, 75))
    fg = float((a > 0).mean())
    print("%-14s %-52s %-8s %-6d %-9.0f %-9.0f %-9.0f %-8.4f" % (
        st, b[:52], "%dx%d" % a.shape, len(counts), p25, med, p75, fg))
    rows.append((st, len(counts), med, p25, p75, fg))

print()
print("=== grouped by stain ===")
by = {}
for st, n, med, p25, p75, fg in rows:
    by.setdefault(st, []).append((n, med, p25, p75, fg))
for st in sorted(by):
    v = np.array(by[st], float)
    print("%-18s files=%d  n_obj(median)=%.1f  area_med(median)=%.0f px  area range=%.0f-%.0f" % (
        st, len(by[st]), np.median(v[:, 0]), np.median(v[:, 1]), v[:, 1].min(), v[:, 1].max()))

print()
print("NOTE: per-object area is a proxy only. CellBinDB does not ship a per-image")
print("      'target type' (cell vs nucleus) field -- the xlsx has no such column.")
