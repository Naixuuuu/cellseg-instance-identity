"""Restore the core-statement box in the loop figure and lay the stack out cleanly.

The previous patch's regex removed the core box along with the conflicting note.
This version rebuilds the lower half of the right panel with explicit coordinates
that cannot collide:

    y 38.0 .. 51.0   core statement box   (features -> predict -> ...)
    y 30.0 .. 36.5   "what this buys" text (3 lines)
    y 20.0 .. 28.5   "NOT a step in this loop" loss note
    y  4.0 .. 16.5   "WHAT IS NOT CLAIMED" box
"""
from __future__ import annotations

import re

P = r"cellseg-plan/audit\draw_loop_figure_v2.py"
src = open(P, encoding="utf-8").read()

# strip any previous version of the three lower blocks so we can re-emit them
src = re.sub(r"    # the consistency term is a LOSS.*?\n\n", "", src, flags=re.S)
src = re.sub(r'    rect\(ax, 49\.0, 25\.5.*?\n\n', "", src, flags=re.S)
src = re.sub(r'    txt\(ax, 67\.0, 35\.2,\n(?:.*\n)*?.*?fs=7\.4, c=GREY\)\n', "", src)
src = re.sub(r'    rect\(ax, 46\.5, 3\.5.*?\n\n', "", src, flags=re.S)
src = re.sub(r'    txt\(ax, 67\.0, 12\.2.*?\n(?:.*\n)*?.*?\n', "", src)
src = re.sub(r'    rect\(ax, 46\.5, 38\.0.*?\n\n', "", src, flags=re.S)

BLOCK = '''
    # ---- lower half of the right panel, explicit non-overlapping bands ----
    # band 1: core statement
    rect(ax, 46.5, 38.0, 41.0, 12.6, "white", LOOP, 2.0)
    txt(ax, 67.0, 47.2,
        "features -> predict -> re-average within groups -> features -> predict",
        fs=8.0, w="bold", c=LOOP)
    txt(ax, 67.0, 41.8,
        "the network's own output reshapes the representation\\n"
        "on which its next prediction is made",
        fs=7.6, c=INK)

    # band 2: the hypothesis
    txt(ax, 67.0, 33.4,
        "what this buys (a hypothesis, not a result): a wrong grouping mixes\\n"
        "dissimilar features and leaves a locally inconsistent representation",
        fs=7.0, c=GREY)

    # band 3: the consistency term is a LOSS, not a forward step in the loop
    rect(ax, 49.0, 21.0, 37.0, 8.0, "#FFF6E5", "#8A5A1E", 1.7, ls=(0, (4, 3)))
    txt(ax, 67.5, 26.9, "NOT a step in this loop", fs=7.6, w="bold", c="#8A5A1E")
    txt(ax, 67.5, 24.4, "overlapping-window consistency is a training LOSS,", fs=6.5, c="#8A5A1E")
    txt(ax, 67.5, 22.4, "evaluated on the output, after the forward pass", fs=6.5, c="#8A5A1E")

    # band 4: what is not claimed
    rect(ax, 46.5, 4.0, 41.0, 12.5, WARN_F, WARN, 1.8, ls=(0, (5, 3)))
    txt(ax, 67.0, 13.4, "WHAT IS NOT CLAIMED", fs=8.6, w="bold", c=WARN)
    txt(ax, 67.0, 8.6,
        "correction is not guaranteed;  global consistency is not proved;\\n"
        "the measured upper bound on the gain over a parameter-free\\n"
        "structural rule is small (see the paper)",
        fs=7.0, c=WARN)

'''

anchor = "    for ext in (\"png\", \"pdf\", \"svg\"):"
if anchor in src:
    src = src.replace(anchor, BLOCK + anchor, 1)
    print("inserted lower-half block")
else:
    print("WARNING: anchor not found")

open(P, "w", encoding="utf-8").write(src)
print("patched", P)
