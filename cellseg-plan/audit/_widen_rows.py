"""Widen the row spacing so horizontal arrows have a real corridor.

Diagnosis from the audit: the five "skip" arrows run at y = row_centre and every
row block is 7.4 tall with 9.5 spacing, i.e. a 2.1-unit gap. The RFB-to-decoder
arrows therefore pass straight through the decoder blocks.

Fix: make the blocks shorter (6.2) and the spacing larger (11.5), which opens a
5.3-unit corridor -- wide enough for the arrow and its label to sit between rows
without touching either block.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_unet_optionC_v2.py"
src = open(P, encoding="utf-8").read()
before = src

src = src.replace("    EW, EH = 16.0, 7.4", "    EW, EH = 16.0, 6.2")
src = src.replace("    DW, DH = 16.0, 7.4", "    DW, DH = 16.0, 6.2")
src = src.replace("    RW, RH = 13.0, 5.4", "    RW, RH = 13.0, 4.4")
src = src.replace("    rows = [63.0, 53.5, 44.0, 34.5]", "    rows = [63.0, 51.5, 40.0, 28.5]")

# the decoder now spans rows 1..3, so its lowest block sits lower; keep the heads clear
src = src.replace('txt(ax, 81.0, 30.0, "1/4: finest decoder level", fs=6.3, w="bold", c=STD)',
                  'txt(ax, 81.0, 24.6, "1/4: finest decoder level", fs=6.3, w="bold", c=STD)')
src = src.replace("    arr(ax, (94.0, 30.0), (hx + hw - 2.0, 30.0), STD, 1.6)",
                  "    arr(ax, (94.0, 33.0), (hx + hw - 2.0, 33.0), STD, 1.6)")
src = src.replace("    arr(ax, (hx + hw - 2.0, 30.0), (hx + hw - 2.0, 27.2), STD, 1.6)",
                  "    arr(ax, (hx + hw - 2.0, 33.0), (hx + hw - 2.0, 27.2), STD, 1.6)")
src = src.replace("    arr(ax, (hx + hw - 2.0, 30.0), (hx + hw - 2.0, 18.7), STD, 1.6)",
                  "    arr(ax, (hx + hw - 2.0, 33.0), (hx + hw - 2.0, 18.7), STD, 1.6)")
src = src.replace("    arr(ax, (94.0, 68.0), (94.0, 30.0), STD, 1.6)",
                  "    arr(ax, (94.0, 68.0), (94.0, 33.0), STD, 1.6)")

# skip label sits in the corridor, just above the arrow line
src = src.replace('txt(ax, (43.5 + RW + x) / 2, y + 1.9, "skip", fs=6.1, c=PRIOR)',
                  'txt(ax, (43.5 + RW + x) / 2, y + 0.0, "skip", fs=6.1, c=PRIOR)')

# the "encoder stage 1 -> 1/2" caption sat on its own arrow: move it above the run
src = src.replace('txt(ax, 44.0 - 6.5, 83.2, "encoder stage 1 → 1/2", fs=6.0, c=OURS, ha="right")',
                  'txt(ax, 44.0 - 6.5, 84.4, "encoder stage 1 → 1/2", fs=6.0, c=OURS, ha="right")')

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
