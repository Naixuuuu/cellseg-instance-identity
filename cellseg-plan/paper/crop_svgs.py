"""Crop the gpt-6 SVGs to their actual content bounding box.

Reason: the script writes a fixed viewBox of 0 0 1600 700 but the drawing only
occupies the upper part, leaving a large white band. For a paper figure the
canvas must hug the content.
"""
from __future__ import annotations

import glob
import os
import re

SRC = r"cellseg-plan/paper\paper_figures"
DST = os.path.join(SRC, "fixed")
os.makedirs(DST, exist_ok=True)

NUM = r"([0-9.]+)"

for p in sorted(glob.glob(os.path.join(SRC, "*.svg"))):
    s = open(p, encoding="utf-8").read()

    maxx = maxy = 0.0

    for m in re.finditer(r'<text x="' + NUM + r'" y="' + NUM + r'"', s):
        maxx = max(maxx, float(m.group(1)))
        maxy = max(maxy, float(m.group(2)))

    for m in re.finditer(r'<rect x="' + NUM + r'" y="' + NUM + r'" width="' + NUM + r'" height="' + NUM + r'"', s):
        maxx = max(maxx, float(m.group(1)) + float(m.group(3)))
        maxy = max(maxy, float(m.group(2)) + float(m.group(4)))

    for m in re.finditer(r'<circle cx="' + NUM + r'" cy="' + NUM + r'" r="' + NUM + r'"', s):
        maxx = max(maxx, float(m.group(1)) + float(m.group(3)))
        maxy = max(maxy, float(m.group(2)) + float(m.group(3)))

    for m in re.finditer(r'<path d="M' + NUM + r',' + NUM + r' L' + NUM + r',' + NUM + r'"', s):
        maxx = max(maxx, float(m.group(1)), float(m.group(3)))
        maxy = max(maxy, float(m.group(2)), float(m.group(4)))

    pad = 18.0
    w = maxx + pad
    h = maxy + pad

    out = s.replace(
        'viewBox="0 0 1600 700"',
        'viewBox="0 0 %.0f %.0f"' % (w, h),
        1,
    )
    # the background rect must cover the cropped canvas, not the old one
    out = out.replace('<rect width="1600" height="700" fill="white"/>',
                      '<rect width="%.0f" height="%.0f" fill="white"/>' % (w, h), 1)
    # keep the physical size proportional
    out = re.sub(r'width="192mm" height="84mm"',
                 'width="%.1fmm" height="%.1fmm"' % (192.0, 192.0 * h / w), out, count=1)

    name = os.path.basename(p)
    op = os.path.join(DST, name)
    open(op, "w", encoding="utf-8").write(out)
    print("%-36s content %.0f x %.0f  -> %s" % (name, w, h, op))
