"""Attach owner-rect indices to the in-box labels of draw_unet_optionC.py.

Without this, the collision check reports every label as colliding with its own
container, which is intended. Each `rect(...)` now returns its index and each
in-box `txt(...)` passes `own=<that index>`.
"""
from __future__ import annotations

import re

P = r"cellseg-plan/audit\draw_unet_optionC.py"
src = open(P, encoding="utf-8").read()

# --- BAND A: GFB block
src = src.replace(
    "    rect(ax, gx, gy, gw, gh, OURS_F, OURS, 3.0)\n"
    "    txt(ax, gx + gw / 2, gy + gh - 1.9, \"★ GFB   Group-Feedback Block\",\n"
    "        fs=9.0, w=\"bold\", c=OURS)\n"
    "    txt(ax, gx + gw / 2, gy + 1.4,\n"
    "        \"at 1/2:  0.2445% mixed cells · 271,577 informative windows · 1.0127 inst/cell\",\n"
    "        fs=6.1, c=OURS)\n",
    "    _g = rect(ax, gx, gy, gw, gh, OURS_F, OURS, 3.0)\n"
    "    txt(ax, gx + gw / 2, gy + gh - 1.9, \"★ GFB   Group-Feedback Block\",\n"
    "        fs=9.0, w=\"bold\", c=OURS, own=_g)\n"
    "    txt(ax, gx + gw / 2, gy + 1.4,\n"
    "        \"at 1/2:  0.2445% mixed cells · 271,577 informative windows · 1.0127 inst/cell\",\n"
    "        fs=6.1, c=OURS, own=_g)\n",
)

# --- upsample box
src = src.replace(
    "    rect(ax, 21.0, 79.6, 10.0, 4.6, OURS_F, OURS, 1.5, ls=(0, (3, 2)))\n"
    "    txt(ax, 26.0, 82.0, \"×2 upsample\", fs=6.3, w=\"bold\", c=OURS)\n"
    "    txt(ax, 26.0, 80.6, \"144 @ 1/4 → 1/2\", fs=5.8, c=OURS)\n",
    "    _u = rect(ax, 21.0, 79.6, 10.0, 4.6, OURS_F, OURS, 1.5, ls=(0, (3, 2)))\n"
    "    txt(ax, 26.0, 82.0, \"×2 upsample\", fs=6.3, w=\"bold\", c=OURS, own=_u)\n"
    "    txt(ax, 26.0, 80.6, \"144 @ 1/4 → 1/2\", fs=5.8, c=OURS, own=_u)\n",
)

# --- "what it feeds" note
src = src.replace(
    "    rect(ax, nx, ny, nw, nh, \"white\", OURS, 1.5)\n"
    "    txt(ax, nx + nw / 2, ny + nh / 2,\n"
    "        \"its grouping feeds the boundary / seed path, not the 1/4 logits\",\n"
    "        fs=6.3, w=\"bold\", c=OURS)\n",
    "    _n = rect(ax, nx, ny, nw, nh, \"white\", OURS, 1.5)\n"
    "    txt(ax, nx + nw / 2, ny + nh / 2,\n"
    "        \"its grouping feeds the boundary / seed path, not the 1/4 logits\",\n"
    "        fs=6.3, w=\"bold\", c=OURS, own=_n)\n",
)

# --- AAM
src = src.replace(
    "    rect(ax, 1.0, 64.0, 8.0, 6.0, PRIOR_F, PRIOR, 1.8)\n"
    "    txt(ax, 5.0, 68.6, \"AAM\", fs=7.8, w=\"bold\", c=PRIOR)\n"
    "    txt(ax, 5.0, 66.9, \"stats → γ, β\", fs=5.6)\n"
    "    txt(ax, 5.0, 65.4, \"no stain lbl\", fs=5.4, c=STD)\n",
    "    _a = rect(ax, 1.0, 64.0, 8.0, 6.0, PRIOR_F, PRIOR, 1.8)\n"
    "    txt(ax, 5.0, 68.6, \"AAM\", fs=7.8, w=\"bold\", c=PRIOR, own=_a)\n"
    "    txt(ax, 5.0, 66.9, \"stats → γ, β\", fs=5.6, own=_a)\n"
    "    txt(ax, 5.0, 65.4, \"no stain lbl\", fs=5.4, c=STD, own=_a)\n",
)

# --- encoder blocks
src = src.replace(
    "        rect(ax, enc_x, y, EW, EH, PRIOR_F, PRIOR, 1.8)\n"
    "        txt(ax, enc_x + EW / 2, y + EH - 1.9, nm, fs=8.3, w=\"bold\", c=PRIOR)\n"
    "        txt(ax, enc_x + EW / 2, y + EH / 2 - 0.6, sh, fs=8.6, w=\"bold\")\n",
    "        _e = rect(ax, enc_x, y, EW, EH, PRIOR_F, PRIOR, 1.8)\n"
    "        txt(ax, enc_x + EW / 2, y + EH - 1.9, nm, fs=8.3, w=\"bold\", c=PRIOR, own=_e)\n"
    "        txt(ax, enc_x + EW / 2, y + EH / 2 - 0.6, sh, fs=8.6, w=\"bold\", own=_e)\n",
)

# --- RFB blocks
src = src.replace(
    "        rect(ax, 47.0 - RW / 2, ry, RW, RH, PRIOR_F, PRIOR, 1.6)\n"
    "        txt(ax, 47.0, ry + RH - 1.7, \"RFB%d\" % (i + 1), fs=7.7, w=\"bold\", c=PRIOR)\n"
    "        txt(ax, 47.0, ry + RH / 2 - 0.5, sh, fs=7.3)\n",
    "        _r = rect(ax, 47.0 - RW / 2, ry, RW, RH, PRIOR_F, PRIOR, 1.6)\n"
    "        txt(ax, 47.0, ry + RH - 1.7, \"RFB%d\" % (i + 1), fs=7.7, w=\"bold\", c=PRIOR, own=_r)\n"
    "        txt(ax, 47.0, ry + RH / 2 - 0.5, sh, fs=7.3, own=_r)\n",
)

# --- decoder blocks
src = src.replace(
    "        rect(ax, dec_x, y, DW, DH, PRIOR_F, PRIOR, 1.6)\n"
    "        txt(ax, dec_x + DW / 2, y + DH - 1.9, nm, fs=8.3, w=\"bold\", c=PRIOR)\n"
    "        txt(ax, dec_x + DW / 2, y + DH / 2 - 0.6, sh, fs=8.1, w=\"bold\")\n",
    "        _d = rect(ax, dec_x, y, DW, DH, PRIOR_F, PRIOR, 1.6)\n"
    "        txt(ax, dec_x + DW / 2, y + DH - 1.9, nm, fs=8.3, w=\"bold\", c=PRIOR, own=_d)\n"
    "        txt(ax, dec_x + DW / 2, y + DH / 2 - 0.6, sh, fs=8.1, w=\"bold\", own=_d)\n",
)

# --- FiLM
src = src.replace(
    "    rect(ax, 89.5, 62.0, 10.0, 6.0, \"#F3E5F5\", \"#6A1B9A\", 1.8)\n"
    "    txt(ax, 94.5, 66.4, \"FiLM\", fs=7.7, w=\"bold\", c=\"#6A1B9A\")\n"
    "    txt(ax, 94.5, 64.8, \"stain head\", fs=5.6)\n"
    "    txt(ax, 94.5, 63.4, \"→ γ, β\", fs=6.0, w=\"bold\")\n",
    "    _f = rect(ax, 89.5, 62.0, 10.0, 6.0, \"#F3E5F5\", \"#6A1B9A\", 1.8)\n"
    "    txt(ax, 94.5, 66.4, \"FiLM\", fs=7.7, w=\"bold\", c=\"#6A1B9A\", own=_f)\n"
    "    txt(ax, 94.5, 64.8, \"stain head\", fs=5.6, own=_f)\n"
    "    txt(ax, 94.5, 63.4, \"→ γ, β\", fs=6.0, w=\"bold\", own=_f)\n",
)

# --- heads: boundary / semantic / watershed
for var, x, y, w, h, fc, ec in (
    ("_hb", "hx", "22.0", "hw", "6.6", "OURS_F", "OURS"),
    ("_hs", "hx", "14.0", "hw", "6.6", "STD_F", "STD"),
    ("_hw", "hx", "6.0", "hw", "6.6", "STD_F", "STD"),
):
    src = src.replace(
        "    rect(ax, %s, %s, %s, %s, %s, %s, 1.%s)\n" % (x, y, w, h, fc, ec, "8" if var == "_hb" else "7"),
        "    %s = rect(ax, %s, %s, %s, %s, %s, %s, 1.%s)\n" % (var, x, y, w, h, fc, ec, "8" if var == "_hb" else "7"),
        1,
    )

src = re.sub(r"(txt\(ax, hx \+ hw / 2, 26\.9,.*?c=OURS)\)", r"\1, own=_hb)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 25\.0, \"1×1 conv → C_b @ 1/4\", fs=6\.4)\)", r"\1, own=_hb)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 23\.2,.*?c=OURS)\)", r"\1, own=_hb)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 18\.9,.*?c=STD)\)", r"\1, own=_hs)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 17\.0, \"1×1 conv → 1 ch @ 1/4\", fs=6\.4)\)", r"\1, own=_hs)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 15\.2,.*?c=STD)\)", r"\1, own=_hs)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 10\.9,.*?c=STD)\)", r"\1, own=_hw)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 9\.0,.*?c=STD)\)", r"\1, own=_hw)", src)
src = re.sub(r"(txt\(ax, hx \+ hw / 2, 7\.2,.*?c=STD)\)", r"\1, own=_hw)", src)

# --- why-not-bottleneck box
src = src.replace(
    "    rect(ax, wx, wy, ww, wh, BAD_F, BAD, 1.6, ls=(0, (4, 3)))\n"
    "    txt(ax, wx + ww / 2, wy + wh - 2.0, \"why 1/2 and not the bottleneck\",\n"
    "        fs=6.9, w=\"bold\", c=BAD)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 4.3, \"1/2  :  0.2445% mixed cells\", fs=6.1, c=BAD)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 6.0, \"1/8  :  25.17%\", fs=6.1, c=BAD)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 7.7, \"1/32 :  81.49%  → ill-posed\", fs=6.1, c=BAD)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 9.4, \"all 1,044 tiles, measured\", fs=5.7, c=BAD)\n",
    "    _w = rect(ax, wx, wy, ww, wh, BAD_F, BAD, 1.6, ls=(0, (4, 3)))\n"
    "    txt(ax, wx + ww / 2, wy + wh - 2.0, \"why 1/2 and not the bottleneck\",\n"
    "        fs=6.9, w=\"bold\", c=BAD, own=_w)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 4.3, \"1/2  :  0.2445% mixed cells\", fs=6.1, c=BAD, own=_w)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 6.0, \"1/8  :  25.17%\", fs=6.1, c=BAD, own=_w)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 7.7, \"1/32 :  81.49%  → ill-posed\", fs=6.1, c=BAD, own=_w)\n"
    "    txt(ax, wx + ww / 2, wy + wh - 9.4, \"all 1,044 tiles, measured\", fs=5.7, c=BAD, own=_w)\n",
)

open(P, "w", encoding="utf-8").write(src)
print("owners attached")
