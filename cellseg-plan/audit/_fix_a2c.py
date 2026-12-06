"""Final nudges on the A2 figure.

Two cosmetic collisions the geometric audit does not see, because the affected
labels are outside every rect it knows about:

* the two lines "side branch: ..." / "the semantic head still reads up3" sat on
  the GFB border -> lift them into the empty band above it
* the long route arrow clipped the top of the semantic-head box -> drop the box
  and re-aim the elbow
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_arch_A2.py"
src = open(P, encoding="utf-8").read()
before = src

src = src.replace('txt(ax, 55.0, 34.2, "side branch: the main path is untouched", fs=6.2, w="bold", c=OURS)',
                  'txt(ax, 55.0, 38.6, "side branch: the main path is untouched", fs=6.2, w="bold", c=OURS)')
src = src.replace('txt(ax, 55.0, 32.6, "the semantic head still reads up3 directly", fs=6.2, c=STD)',
                  'txt(ax, 55.0, 37.0, "the semantic head still reads up3 directly", fs=6.2, c=STD)')

src = src.replace("_hs = rect(ax, 74.0, 22.0, 24.0, 7.4, STD_F, STD, 1.7)",
                  "_hs = rect(ax, 74.0, 17.5, 24.0, 7.4, STD_F, STD, 1.7)")
src = src.replace('txt(ax, 86.0, 27.4, "semantic head"', 'txt(ax, 86.0, 22.9, "semantic head"')
src = src.replace('txt(ax, 86.0, 25.4, "1×1 conv → 1 ch @ 1/4"', 'txt(ax, 86.0, 20.9, "1×1 conv → 1 ch @ 1/4"')
src = src.replace('txt(ax, 86.0, 23.5, "bilinear ×4 → full resolution"', 'txt(ax, 86.0, 19.0, "bilinear ×4 → full resolution"')

src = src.replace("    arr(ax, (dec_x[1] + DW + 1.2, 30.0), (86.0, 30.0), STD, 1.6)",
                  "    arr(ax, (dec_x[1] + DW + 1.2, 30.0), (89.5, 30.0), STD, 1.6)")
src = src.replace("    arr(ax, (86.0, 30.0), (86.0, 29.6), STD, 1.6)",
                  "    arr(ax, (89.5, 30.0), (89.5, 26.0), STD, 1.6)\n"
                  "    arr(ax, (89.5, 26.0), (86.0, 26.0), STD, 1.6)\n"
                  "    arr(ax, (86.0, 26.0), (86.0, 25.1), STD, 1.6)")

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
