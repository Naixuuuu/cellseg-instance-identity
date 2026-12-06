"""One-off patch: reposition the loss note in the loop figure so nothing overlaps.

The consistency term is a training LOSS evaluated after the forward pass, not a
step inside the loop. An earlier revision drew it as step 3 of the cycle, which
was wrong; this patch puts it outside the cycle in a computed free slot.
"""
from __future__ import annotations

import re

P = r"cellseg-plan/audit\draw_loop_figure_v2.py"

src = open(P, encoding="utf-8").read()

# 1) drop the previous (conflicting) loss-note block if present
src = re.sub(r"    # the consistency term is a LOSS.*?\n\n", "", src, flags=re.S)

# 2) move the "what this buys" text down, out of the core box's way
src = src.replace("txt(ax, 67.0, 32.6,", "txt(ax, 67.0, 35.2,")

# 3) move the WHAT IS NOT CLAIMED box to the bottom of the canvas
src = src.replace(
    "rect(ax, 46.5, 16.5, 41.0, 12.0, WARN_F, WARN, 1.8, ls=(0, (5, 3)))",
    "rect(ax, 46.5, 3.5, 41.0, 12.0, WARN_F, WARN, 1.8, ls=(0, (5, 3)))",
)
src = src.replace('txt(ax, 67.0, 25.2, "WHAT IS NOT CLAIMED"',
                  'txt(ax, 67.0, 12.2, "WHAT IS NOT CLAIMED"')
src = src.replace("txt(ax, 67.0, 20.7,", "txt(ax, 67.0, 7.7,")

# 4) insert the loss note in the computed free slot (y = 25.5 .. 33.3)
NOTE = (
    '    rect(ax, 49.0, 25.5, 37.0, 7.8, "#FFF6E5", "#8A5A1E", 1.7, ls=(0, (4, 3)))\n'
    '    txt(ax, 67.5, 31.2, "NOT a step in this loop", fs=7.6, w="bold", c="#8A5A1E")\n'
    '    txt(ax, 67.5, 28.8, "overlapping-window consistency is a training LOSS,", fs=6.6, c="#8A5A1E")\n'
    '    txt(ax, 67.5, 26.8, "evaluated on the output, after the forward pass", fs=6.6, c="#8A5A1E")\n'
    "\n"
)
anchor = "    txt(ax, 67.0, 35.2,"
if anchor in src:
    src = src.replace(anchor, NOTE + anchor, 1)
    print("inserted loss note")
else:
    print("WARNING: anchor for the loss note not found")

open(P, "w", encoding="utf-8").write(src)
print("patched", P)
