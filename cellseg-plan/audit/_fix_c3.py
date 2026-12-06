"""Route the head arrows clear of the decoder blocks.

The extended audit reports five labels with a stroke through them. The offenders
are the two long arrows that carry the 1/4 decoder output down to the heads: they
start at the decoder's right edge and cut diagonally across the up3 and up2 blocks
and their text. Routing them down the outside of the right-hand column removes the
crossings without changing what the figure says.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_unet_optionC.py"
src = open(P, encoding="utf-8").read()
before = src

src = src.replace(
    "arr(ax, (dec_x + DW + 0.5, 73.0), (hx + hw - 3.0, 28.9), OURS, 1.7, rad=0.18)",
    "arr(ax, (dec_x + 5.0 + DW + 0.6, 72.0), (hx + hw - 3.0, 28.9), OURS, 1.7, rad=0.05)",
)
src = src.replace(
    "arr(ax, (dec_x + DW + 0.5, 73.6), (hx + hw - 3.0, 20.9), STD, 1.6, rad=0.14)",
    "arr(ax, (hx + hw + 2.5, 72.0), (hx + hw - 3.0, 20.9), STD, 1.6, rad=0.0)",
)

# give the two routes a short shared stub so their origin is unambiguous
src = src.replace(
    'txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 72.8, "1/4: finest decoder level", fs=6.2, w="bold", c=STD)',
    'txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 72.8, "1/4: finest decoder level", fs=6.2, w="bold", c=STD)\n'
    '    arr(ax, (dec_x + 5.0 + DW / 2, rows[0] + EH + 0.3),\n'
    '        (dec_x + 5.0 + DW + 1.5, 71.0), STD, 1.4)',
)

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
