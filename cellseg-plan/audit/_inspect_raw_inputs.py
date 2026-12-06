"""Inspect raw CellBinDB input images: channels, dtype, dynamic range per stain.

Motivation: the AAM module's conditioning signal is built from per-channel
appearance statistics. Whether that is even well defined depends on whether the
four stains share a channel structure and comparable dynamic range.
"""
import glob
import json
import os

import numpy as np
import tifffile

D = r"cellseg-plan/audit\real_masks"
CD = r"cellseg-plan/audit\zip_cd.json"

# map basename -> stain folder from the central directory
entries = json.load(open(CD, encoding="utf-8"))
stain_of = {}
for e in entries:
    parts = e["name"].split("/")
    if len(parts) >= 3 and parts[0] == "CellBinDB":
        stain_of[os.path.basename(e["name"])] = parts[1]

print("%-58s %-16s %-12s %-9s %-8s %s" % ("file", "stain_dir", "shape", "dtype", "channels", "per-channel min/median/max"))
print("-" * 150)
for p in sorted(glob.glob(os.path.join(D, "*-img.tif"))):
    b = os.path.basename(p)
    a = tifffile.imread(p)
    st = stain_of.get(b, "?")
    if a.ndim == 2:
        chans = a[None, ...]
    elif a.ndim == 3:
        chans = np.moveaxis(a, -1, 0) if a.shape[-1] in (3, 4) else a
    else:
        chans = a.reshape(-1, *a.shape[-2:])
    stats = []
    for c in chans[:4]:
        stats.append("%d/%.0f/%d" % (c.min(), np.median(c), c.max()))
    print("%-58s %-16s %-12s %-9s %-8d %s" % (b[:58], st, str(a.shape), str(a.dtype), chans.shape[0], "  ".join(stats)))
print()
print("legend: min/median/max per channel (first up to 4 channels)")
