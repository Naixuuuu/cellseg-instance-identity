"""Enlarge the AAM box and remove a caption that sat on a skip arrow.

The AAM box was 7.6 units tall but carried four lines; the last line fell outside
the border, which the text-vs-rect audit cannot see because the line has no owner
rect of its own. Fix the box, then re-check.
"""
from __future__ import annotations

P = r"cellseg-plan/audit\draw_arch_A2.py"
src = open(P, encoding="utf-8").read()
before = src

src = src.replace("_a = rect(ax, 1.5, 78.0, 7.0, 7.6, PRIOR_F, PRIOR, 1.8)",
                  "_a = rect(ax, 1.2, 76.2, 8.0, 10.6, PRIOR_F, PRIOR, 1.8)")
src = src.replace('txt(ax, 5.0, 83.6, "AAM", fs=7.6, w="bold", c=PRIOR, own=_a)',
                  'txt(ax, 5.2, 85.3, "AAM", fs=7.6, w="bold", c=PRIOR, own=_a)')
src = src.replace('txt(ax, 5.0, 81.9, "stats", fs=5.6, own=_a)',
                  'txt(ax, 5.2, 83.3, "image stats", fs=5.4, own=_a)')
src = src.replace('txt(ax, 5.0, 80.6, "→ γ, β", fs=5.8, own=_a)',
                  'txt(ax, 5.2, 81.7, "→ γ, β", fs=5.8, w="bold", own=_a)')
src = src.replace('txt(ax, 5.0, 79.2, "no stain lbl", fs=5.2, c=STD, own=_a)',
                  'txt(ax, 5.2, 80.2, "no stain labels", fs=5.1, c=STD, own=_a)')
src = src.replace('txt(ax, 5.0, 76.4, "appearance-cond.\\nnormalization [prior]", fs=5.4, c=PRIOR)',
                  'txt(ax, 5.2, 78.4, "appearance-cond.", fs=5.0, c=PRIOR, own=_a)\n'
                  '    txt(ax, 5.2, 77.3, "normalization [prior]", fs=5.0, c=PRIOR, own=_a)')

# the caption sat on the third skip arrow; drop it, the figure already implies it
src = src.replace('txt(ax, 83.0, 41.4, "Decoder ascends; the finest level is 1/4.", fs=6.2, c=STD)', "")

open(P, "w", encoding="utf-8").write(src)
print("changed" if src != before else "NO CHANGE")
