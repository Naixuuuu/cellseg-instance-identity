"""Final layout pass on the option-C architecture figure.

Three concrete defects reported by the audit, each fixed at its cause rather than
nudged:

1. RFB labels collided with their own second line -> the block carries a single
   combined line ("RFB1  64 @ 1/4") instead of two stacked lines.
2. The "1/4: finest decoder level" caption collided with the boundary-head label
   -> it moves to the empty band above the decoder column.
3. "skip" labels sat on their arrows -> they move into the corridor, offset from
   the line by a full label height.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_unet_optionC_v2.py"
src = open(P, encoding="utf-8").read()
before = src

# 1) one line per RFB block
src = src.replace(
    '        _r = rect(ax, 43.5, ry, RW, RH, PRIOR_F, PRIOR, 1.6)\n'
    '        txt(ax, 50.0, ry + RH - 1.7, "RFB%d" % (i + 1), fs=7.7, w="bold", c=PRIOR, own=_r)\n'
    '        txt(ax, 50.0, ry + RH / 2 - 0.5, sh, fs=7.3, own=_r)\n',
    '        _r = rect(ax, 43.5, ry, RW, RH, PRIOR_F, PRIOR, 1.6)\n'
    '        txt(ax, 50.0, ry + RH / 2 + 1.3, "RFB%d" % (i + 1), fs=7.6, w="bold", c=PRIOR, own=_r)\n'
    '        txt(ax, 50.0, ry + RH / 2 - 1.3, sh, fs=7.2, own=_r)\n',
)
src = src.replace("    RW, RH = 13.5, 6.2", "    RW, RH = 13.5, 7.0")

# 2) caption into the clear band above the decoder
src = src.replace(
    'txt(ax, 81.0, 97.0, "", fs=1, c=STD, count=False)',
    'txt(ax, 81.0, 74.8, "1/4 = finest decoder level", fs=6.3, w="bold", c=STD)',
)
src = src.replace(
    'txt(ax, 81.0, 76.8, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)',
    'txt(ax, 81.0, 72.8, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)',
)

# 3) skip labels fully clear of the dashed line
src = src.replace(
    'txt(ax, (43.5 + RW + x) / 2, y + 0.0, "skip", fs=6.1, c=PRIOR)',
    'txt(ax, (43.5 + RW + x) / 2, y + 2.4, "skip", fs=6.1, c=PRIOR)',
)

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
