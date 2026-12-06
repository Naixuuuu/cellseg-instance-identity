"""Reproduce the cohort accounting from the copy of CellBinDB on the GPU box.

If the numbers here match audit/analysis_merge_accounting.json, the remote data is
the same archive we audited locally -- a reproducibility check, not a new result.

Expected: 1,044 tiles, 107,936 labels, 232 affected, 6,448 merged,
1 degenerate tile contributing 5,465, 983 on the other 231.
"""
import glob
import os

import numpy as np
import tifffile
from scipy import ndimage as ndi

ROOT = "/home/waas/cellseg/data/CellBinDB"
S8 = ndi.generate_binary_structure(2, 2)

files = sorted(glob.glob(os.path.join(ROOT, "*", "*", "*-instancemask.tif")))
print("tiles:", len(files))

total_labels = 0
affected = 0
merged = 0
per_tile = []
for p in files:
    a = tifffile.imread(p).astype(np.int64)
    fg = a > 0
    labels, counts = np.unique(a[fg], return_counts=True)
    n = int(labels.size)
    cc8 = int(ndi.label(fg, structure=S8)[1]) if fg.any() else 0
    m = n - cc8
    total_labels += n
    merged += m
    affected += 1 if m > 0 else 0
    per_tile.append((m, n, float(np.median(counts)) if n else 0.0, os.path.basename(p)))

per_tile.sort(reverse=True)
deg = [t for t in per_tile if t[2] <= 4 or (t[1] and np.mean([1]) == 1)]
print("labels:", total_labels)
print("tiles affected:", affected)
print("instances merged:", merged)
print("top-3 tiles:", [(t[0], t[1], round(t[2], 1), t[3][:40]) for t in per_tile[:3]])
clean = merged - per_tile[0][0]
clean_aff = affected - 1
print("excluding worst tile: merged=%d affected=%d" % (clean, clean_aff))
print("EXPECTED: labels=107936 affected=232 merged=6448 clean=983 clean_aff=231")
