"""Verify the claim the reviewer flagged as unverified:

    input image resolution == instance-mask resolution

The whole scale argument (network 1/s  <->  mask aggregation stride s/2) rests on
it. If the masks are stored at a different resolution than the raw images, the
conversion is wrong and the "attach at 1/4" reasoning loses its evidence.

This reads every raw `-img.tif` and `-mask.tif` / `-instancemask.tif` available
locally, groups them by tile stem, and reports every case where the two shapes
disagree.
"""
from __future__ import annotations

import glob
import os
import re

import tifffile

ROOTS = [
    r"cellseg-plan/audit\real_masks",
    r"cellseg-plan/audit\demo",
]

pat = re.compile(r"^(?P<stem>.+?)-(?P<kind>img|mask|instancemask)\.tif$", re.I)

tiles: dict[str, dict[str, tuple]] = {}
for root in ROOTS:
    for p in glob.glob(os.path.join(root, "**", "*.tif"), recursive=True):
        m = pat.match(os.path.basename(p))
        if not m:
            continue
        try:
            a = tifffile.imread(p)
        except Exception as e:
            print("  read fail %s: %s" % (os.path.basename(p), e))
            continue
        tiles.setdefault(m.group("stem"), {})[m.group("kind").lower()] = (a.shape, str(a.dtype))

print("tiles resolved: %d" % len(tiles))
print()
hdr = "%-52s %-18s %-18s %-18s %s"
print(hdr % ("stem", "img", "mask", "instancemask", "verdict"))
print("-" * 118)

bad = 0
both = 0
for stem, kinds in sorted(tiles.items()):
    img = kinds.get("img")
    msk = kinds.get("mask")
    ins = kinds.get("instancemask")
    if img is None:
        continue
    ref = img[0][:2]
    notes = []
    if msk is not None:
        both += 1
        if msk[0][:2] != ref:
            notes.append("MASK %s != IMG %s" % (msk[0][:2], ref))
    if ins is not None:
        if ins[0][:2] != ref:
            notes.append("INST %s != IMG %s" % (ins[0][:2], ref))
    v = "ok" if not notes else "; ".join(notes)
    if notes:
        bad += 1
    print(hdr % (stem[:50],
                 str(img[0]) if img else "-",
                 str(msk[0]) if msk else "-",
                 str(ins[0]) if ins else "-",
                 v))

print()
print("tiles with both img and mask : %d" % both)
print("tiles where shapes disagree   : %d" % bad)
if bad == 0 and both:
    print("=> input and mask share a resolution on every locally available tile.")
else:
    print("=> conversion must NOT be assumed; the disagreement above changes the mapping.")
