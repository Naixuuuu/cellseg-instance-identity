"""Resolve the last four defects in the A2 architecture figure.

1. The semantic-head box (x 62..86) and the "why 1/4" box (x 62..86) both occupy
   the bottom band, so their labels interleave. The WHY box moves left and the
   semantic head moves right.
2. FiLM's third line "stain" sat on the modulation arrow -> fold it into one line.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_arch_A2.py"
src = open(P, encoding="utf-8").read()
before = src

# 1) move the WHY box left, out of the semantic head's column
src = src.replace("    wx, wy, ww, wh = 62.0, 2.0, 24.0, 13.0",
                  "    wx, wy, ww, wh = 2.0, 12.0, 24.0, 13.0")

# 2) move the semantic head and the watershed further right, clear of the WHY box
src = src.replace("_hs = rect(ax, 62.0, 6.0, 24.0, 7.4, STD_F, STD, 1.7)",
                  "_hs = rect(ax, 74.0, 22.0, 24.0, 7.4, STD_F, STD, 1.7)")
src = src.replace("txt(ax, 74.0, 11.4, \"semantic head\"", "txt(ax, 86.0, 27.4, \"semantic head\"")
src = src.replace("txt(ax, 74.0, 9.4, \"1×1 conv → 1 ch @ 1/4\"", "txt(ax, 86.0, 25.4, \"1×1 conv → 1 ch @ 1/4\"")
src = src.replace("txt(ax, 74.0, 7.5, \"bilinear ×4 → full resolution\"", "txt(ax, 86.0, 23.5, \"bilinear ×4 → full resolution\"")

# re-route the main-path arrow along the right margin instead of through the middle
src = src.replace("    arr(ax, (dec_x[1] + DW / 2, rows[1] - 0.3), (dec_x[1] + DW / 2, 18.0), STD, 1.6)",
                  "    arr(ax, (dec_x[1] + DW + 1.2, rows[1] + DH / 2), (dec_x[1] + DW + 1.2, 30.0), STD, 1.6)")
src = src.replace("    arr(ax, (dec_x[1] + DW / 2, 18.0), (74.0, 18.0), STD, 1.6)",
                  "    arr(ax, (dec_x[1] + DW + 1.2, 30.0), (86.0, 30.0), STD, 1.6)")
src = src.replace("    arr(ax, (74.0, 18.0), (74.0, 13.6), STD, 1.6)",
                  "    arr(ax, (86.0, 30.0), (86.0, 29.6), STD, 1.6)")

# the boundary head and watershed slide right so the WHY box has the left corner
src = src.replace("_hb = rect(ax, 34.0, 12.0, 24.0, 7.4, OURS_F, OURS, 1.8)",
                  "_hb = rect(ax, 34.0, 12.0, 26.0, 7.4, OURS_F, OURS, 1.8)")
src = src.replace("txt(ax, 46.0, 17.4, \"boundary head   (this work)\"", "txt(ax, 47.0, 17.4, \"boundary head   (this work)\"")
src = src.replace("txt(ax, 46.0, 15.4, \"1×1 conv → C_b @ 1/4\"", "txt(ax, 47.0, 15.4, \"1×1 conv → C_b @ 1/4\"")
src = src.replace("txt(ax, 46.0, 13.5, \"feeds the seed path\"", "txt(ax, 47.0, 13.5, \"feeds the seed path\"")
src = src.replace("    arr(ax, (46.0, gy - 0.3), (46.0, 19.6), OURS, 1.9)",
                  "    arr(ax, (47.0, gy - 0.3), (47.0, 19.6), OURS, 1.9)")
src = src.replace("_hw = rect(ax, 34.0, 2.0, 24.0, 7.4, STD_F, STD, 1.7)",
                  "_hw = rect(ax, 34.0, 2.0, 26.0, 7.4, STD_F, STD, 1.7)")
src = src.replace("txt(ax, 46.0, 7.4, \"watershed\"", "txt(ax, 47.0, 7.4, \"watershed\"")
src = src.replace("txt(ax, 46.0, 5.4, \"globally fixed parameters\"", "txt(ax, 47.0, 5.4, \"globally fixed parameters\"")
src = src.replace("txt(ax, 46.0, 3.5, \"seeded from the boundary path\"", "txt(ax, 47.0, 3.5, \"seeded from the boundary path\"")
src = src.replace("    arr(ax, (46.0, 11.9), (46.0, 9.6), STD, 1.6)",
                  "    arr(ax, (47.0, 11.9), (47.0, 9.6), STD, 1.6)")

# 3) FiLM: fold "stain" into the gamma/beta line so nothing sits on the arrow
src = src.replace('txt(ax, 94.75, 66.0, "stain", fs=5.5, own=_f)', "")
src = src.replace('txt(ax, 94.75, 64.7, "→ γ, β", fs=5.8, w="bold", own=_f)',
                  'txt(ax, 94.75, 64.9, "stain → γ, β", fs=5.8, w="bold", own=_f)')

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
