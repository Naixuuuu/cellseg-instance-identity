"""Rasterise the gpt-6 SVGs to PNG with resvg-py.

resvg rejects the SVG's intrinsic size because it is given in millimetres
(width="192mm" height="84mm"). The viewBox is correct, so we rewrite the
intrinsic size to pixels (keeping the aspect ratio) and then render.
"""
from __future__ import annotations

import glob
import os
import re

import resvg_py

SRC = r"cellseg-plan/paper\paper_figures"
PNG = os.path.join(SRC, "png")
TMP = os.path.join(SRC, "_px")
os.makedirs(PNG, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

for p in sorted(glob.glob(os.path.join(SRC, "*.svg"))):
    s = open(p, encoding="utf-8").read()

    m = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', s)
    if not m:
        print("skip (no viewBox):", os.path.basename(p))
        continue
    vw, vh = float(m.group(1)), float(m.group(2))

    # intrinsic size in px, same aspect ratio
    s_px = re.sub(r'width="[0-9.]+mm" height="[0-9.]+mm"',
                  'width="%.0f" height="%.0f"' % (vw, vh), s, count=1)

    tmp_path = os.path.join(TMP, os.path.basename(p))
    open(tmp_path, "w", encoding="utf-8").write(s_px)

    name = os.path.basename(p).replace(".svg", ".png")
    out = os.path.join(PNG, name)
    data = resvg_py.svg_to_bytes(svg_path=tmp_path, width=2400, background="#ffffff")
    with open(out, "wb") as fh:
        fh.write(data)
    print("wrote %-40s %8d bytes" % (name, len(data)))
