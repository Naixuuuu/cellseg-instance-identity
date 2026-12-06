"""Fix overlaps in fig_unet_optionC after the cascade change.

Root cause found by the extended audit: when the decoder blocks were moved into a
diagonal cascade, the skip arrows kept their old fixed target x, so they crossed
the decoder blocks diagonally and their labels landed on block text.

Fixes
-----
* skip arrow target x now follows the cascade, stopping at the block's left edge
* skip labels moved further off the dashed line
* decoder heading and the "1/4: finest decoder level" note separated vertically
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_unet_optionC.py"
src = open(P, encoding="utf-8").read()
before = src

src = src.replace(
    'arr(ax, (47.0 + RW / 2 + 0.3, y), (dec_x - (3 - ri) * 5.0 - 0.3, y), PRIOR, 1.5, ls=(0, (5, 3)))',
    'arr(ax, (47.0 + RW / 2 + 0.3, y), (dec_x - (3 - ri) * 5.0 - 0.8, y), PRIOR, 1.5, ls=(0, (5, 3)))',
)

src = src.replace(
    'txt(ax, (47.0 + RW / 2 + dec_x) / 2, y + 3.4, "skip", fs=6.1, c=PRIOR)',
    'txt(ax, (47.0 + RW / 2 + dec_x - 5.0) / 2, y + 4.4, "skip", fs=6.1, c=PRIOR)',
)

src = src.replace(
    'txt(ax, dec_x - 2.5 + DW / 2, 74.6, "U-shaped decoder   [prior]", fs=9.6, w="bold", c=PRIOR)',
    'txt(ax, dec_x - 2.5 + DW / 2, 76.6, "U-shaped decoder   [prior]", fs=9.6, w="bold", c=PRIOR)',
)
src = src.replace(
    'txt(ax, dec_x - 2.5 + DW / 2, 72.6, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)',
    'txt(ax, dec_x - 2.5 + DW / 2, 74.9, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)',
)
src = src.replace(
    'txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 75.2, "1/4, finest decoder level", fs=6.2, w="bold", c=STD)',
    'txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 72.8, "1/4: finest decoder level", fs=6.2, w="bold", c=STD)',
)

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE (patterns did not match)")
