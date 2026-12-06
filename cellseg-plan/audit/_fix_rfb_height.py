"""Give the RFB blocks room for two lines and move the last caption clear.

The audit shows RFB1..RFB4 labels colliding with their own second line: RH was cut
to 4.4 for corridor space and no longer fits two rows of text. Restore a taller RFB
block and put the third-line text elsewhere.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_unet_optionC_v2.py"
src = open(P, encoding="utf-8").read()
before = src

# RFB blocks need two readable lines
src = src.replace("    RW, RH = 13.0, 4.4", "    RW, RH = 13.5, 6.2")

# the caption no longer fits under the decoder now that it reaches lower
src = src.replace(
    'txt(ax, 81.0, 24.6, "1/4: finest decoder level", fs=6.3, w="bold", c=STD)',
    'txt(ax, 81.0, 97.0, "", fs=1, c=STD, count=False)',
)

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
