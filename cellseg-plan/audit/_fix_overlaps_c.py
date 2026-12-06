"""Fix the three real overlaps visible in the shipped PDF of fig_unet_optionC.

1. the "x2 upsample" block was too small for its two lines -> enlarge it
2. the "skip" and "upsample" labels sat on their own strokes -> offset them off
   the line and record their owner so the detector sees the real geometry
3. the "1/4 (finest decoder level)" label ran to the canvas edge -> move it left

Also wires arrows into the extended audit so annotations drawn over strokes are
reported instead of silently accepted.
"""
from __future__ import annotations

import re

P = r"cellseg-plan/audit\draw_unet_optionC.py"
src = open(P, encoding="utf-8").read()

# ---- 1. enlarge the upsample block so its two lines fit comfortably
src = src.replace(
    "    _u = rect(ax, 21.0, 79.6, 10.0, 4.6, OURS_F, OURS, 1.5, ls=(0, (3, 2)))",
    "    _u = rect(ax, 20.0, 78.6, 13.5, 5.8, OURS_F, OURS, 1.5, ls=(0, (3, 2)))",
)
src = src.replace('txt(ax, 26.0, 82.0, "×2 upsample", fs=6.3, w="bold", c=OURS, own=_u)',
                  'txt(ax, 26.75, 82.7, "×2 upsample", fs=6.4, w="bold", c=OURS, own=_u)')
src = src.replace('txt(ax, 26.0, 80.6, "144 @ 1/4 → 1/2", fs=5.8, c=OURS, own=_u)',
                  'txt(ax, 26.75, 80.3, "144 @ 1/4  →  1/2", fs=6.0, c=OURS, own=_u)')
src = src.replace("arr(ax, (enc_x + EW / 2 + 4.0, rows[0] + EH + 0.3), (26.0, 84.3), OURS, 1.9)",
                  "arr(ax, (enc_x + EW / 2 + 4.0, rows[0] + EH + 0.3), (25.0, 84.7), OURS, 1.9)")
src = src.replace("arr(ax, (31.2, 81.9), (gx + 6.0, gy - 0.3), OURS, 1.9)",
                  "arr(ax, (33.7, 82.0), (gx + 6.0, gy - 0.3), OURS, 1.9)")

# ---- 2. push the "skip" labels clear of their dashed arrows
src = src.replace('txt(ax, (47.0 + RW / 2 + dec_x) / 2, y + 1.8, "skip", fs=6.1, c=PRIOR)',
                  'txt(ax, (47.0 + RW / 2 + dec_x) / 2, y + 3.4, "skip", fs=6.1, c=PRIOR)')

# ---- 2b. move the "upsample" labels off the vertical strokes
src = src.replace('txt(ax, dec_x + DW / 2 - 8.5, (yl + yh) / 2, "↑ upsample", fs=5.9, c=PRIOR)',
                  'txt(ax, dec_x - 2.5 + DW / 2 - 9.5, (yl + yh) / 2, "↑ upsample", fs=5.9, c=PRIOR)')

# ---- 3. pull the "1/4 (finest decoder level)" label back from the edge
src = src.replace(
    'txt(ax, dec_x + 5.0 + DW + 1.0, 75.2, "1/4 (finest decoder level)", fs=6.2, w="bold", c=STD, ha="left")',
    'txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 75.2, "1/4, finest decoder level", fs=6.2, w="bold", c=STD)',
)

# ---- wire arrows into the extended audit
src = src.replace(
    "def arr(ax, p1, p2, c=PRIOR, lw=1.8, ls=\"-\", rad=0.0):\n"
    "    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=\"-|>\", mutation_scale=12,\n"
    "                                 linewidth=lw, color=c, linestyle=ls,\n"
    "                                 shrinkA=0, shrinkB=0,\n"
    "                                 connectionstyle=\"arc3,rad=%.2f\" % rad))",
    "ARROWS: list = []\n\n\n"
    "def arr(ax, p1, p2, c=PRIOR, lw=1.8, ls=\"-\", rad=0.0):\n"
    "    p = FancyArrowPatch(p1, p2, arrowstyle=\"-|>\", mutation_scale=12,\n"
    "                        linewidth=lw, color=c, linestyle=ls,\n"
    "                        shrinkA=0, shrinkB=0,\n"
    "                        connectionstyle=\"arc3,rad=%.2f\" % rad)\n"
    "    ax.add_patch(p)\n"
    "    ARROWS.append((p1, p2, p))",
)

src = src.replace(
    "    n, pairs = count_collisions(fig, ax, TEXTS, RECTS, owner=OWNER)\n"
    "    print(\"text collisions: %d\" % n)\n"
    "    if n:\n"
    "        for kind, i, j in pairs[:12]:\n"
    "            print(\"   %s  %r / %r\" % (kind, TEXTS[i].get_text()[:34],\n"
    "                                      (RECTS[j] if kind == \"text-rect\" else TEXTS[j]).__class__.__name__))",
    "    from layout_audit2 import audit\n"
    "    n_tt, _ = count_collisions(fig, ax, TEXTS, RECTS, owner=OWNER)\n"
    "    n_all, _rep = audit(fig, ax, TEXTS, ARROWS, pad=1.5)\n"
    "    print(\"boxes: text colliding with a foreign box/text = %d\" % n_tt)\n"
    "    print(\"total geometry collisions (incl. labels over strokes) = %d\" % n_all)",
)

open(P, "w", encoding="utf-8").write(src)
print("patched")
