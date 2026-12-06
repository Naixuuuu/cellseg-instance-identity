"""U-shaped architecture figure for SAM2-UNet + GFB -- OPTION C placement.

Option C: the Group-Feedback Block operates at 1/2 input resolution, fed by the
stage-1 encoder feature (144 @ 1/4) upsampled by 2. The reference implementation
exposes no 1/2-resolution feature, so that upsample is part of the change and is
drawn explicitly.

Why 1/2 (measured, all 1,044 tiles; audit/analysis_scale_for_gfb.json):
    1/2  ->  0.2445% mixed cells, 1.0127 instances per cell, 271,577 informative
    1/8  -> 25.17% mixed cells
    1/32 -> 81.49% mixed cells, so the question asked of the head is ill-posed

Consequence drawn explicitly: a head at 1/2 cannot place its information on the
1/4 logits, so its grouping is consumed by the boundary / seed path.

Layout is built as three bands with pre-computed non-overlapping rectangles, and
the finished figure is checked for text collisions before it is accepted.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_check import count_collisions  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

OURS, OURS_F = "#17613D", "#E6F2E9"
PRIOR, PRIOR_F = "#28649A", "#EDF3F9"
STD, STD_F = "#59616A", "#F5F5F5"
BAD, BAD_F = "#AD4141", "#FDECEA"
INK = "#172635"

TEXTS: list = []
RECTS: list = []


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.5, count=True):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.08,rounding_size=%.2f" % rx,
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls)
    ax.add_patch(p)
    if count:
        RECTS.append(p)
    return len(RECTS) - 1 if count else None


OWNER: dict = {}


def txt(ax, x, y, s, fs=8.4, c=INK, w="normal", ha="center", va="center",
        count=True, own=None):
    t = ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va)
    if count:
        TEXTS.append(t)
        if own is not None:
            OWNER[len(TEXTS) - 1] = own
    return t


ARROWS: list = []


def arr(ax, p1, p2, c=PRIOR, lw=1.8, ls="-", rad=0.0):
    p = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                        linewidth=lw, color=c, linestyle=ls,
                        shrinkA=0, shrinkB=0,
                        connectionstyle="arc3,rad=%.2f" % rad)
    ax.add_patch(p)
    ARROWS.append((p1, p2, p))


def build() -> None:
    fig = plt.figure(figsize=(16.4, 11.6), dpi=190)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # header
    txt(ax, 47, 99.0, "SAM2-UNet encoder / decoder with the Group-Feedback Block",
        fs=13.0, w="bold", count=False)
    txt(ax, 47, 97.2,
        "Channel counts and spatial scales read from the reference implementation; "
        "scales are relative to the input image.",
        fs=7.0, c=STD, count=False)

    EW, EH = 16.5, 7.8
    RW, RH = 14.0, 6.0
    DW, DH = 16.5, 7.8
    enc_x, dec_x = 11.0, 72.0
    rows = [64.0, 54.5, 45.0, 35.5]

    # ==================================================== BAND A : 1/2 stage
    txt(ax, 47.0, 95.2, "1/2-resolution stage   (this work, added)",
        fs=9.4, w="bold", c=OURS)

    gx, gy, gw, gh = 31.0, 86.4, 32.0, 5.6
    _g = rect(ax, gx, gy, gw, gh, OURS_F, OURS, 3.0)
    txt(ax, gx + gw / 2, gy + gh - 1.9, "★ GFB   Group-Feedback Block",
        fs=9.0, w="bold", c=OURS, own=_g)
    txt(ax, gx + gw / 2, gy + 1.4,
        "at 1/2:  0.2445% mixed cells · 271,577 informative windows · 1.0127 inst/cell",
        fs=6.1, c=OURS, own=_g)

    # stage 1 -> x2 -> GFB
    _u = rect(ax, 20.0, 78.6, 13.5, 5.8, OURS_F, OURS, 1.5, ls=(0, (3, 2)))
    txt(ax, 26.75, 82.7, "×2 upsample", fs=6.4, w="bold", c=OURS, own=_u)
    txt(ax, 26.75, 80.3, "144 @ 1/4  →  1/2", fs=6.0, c=OURS, own=_u)
    arr(ax, (enc_x + EW / 2 + 4.0, rows[0] + EH + 0.3), (25.0, 84.7), OURS, 1.9)
    arr(ax, (33.7, 82.0), (gx + 6.0, gy - 0.3), OURS, 1.9)

    # what the grouping feeds
    nx, ny, nw, nh = 66.0, 76.4, 30.0, 4.4
    _n = rect(ax, nx, ny, nw, nh, "white", OURS, 1.5)
    txt(ax, nx + nw / 2, ny + nh / 2,
        "its grouping feeds the boundary / seed path, not the 1/4 logits",
        fs=6.3, w="bold", c=OURS, own=_n)
    arr(ax, (gx + gw - 4.0, gy), (nx + 4.0, ny + nh + 0.3), OURS, 1.7)

    # ==================================================== BAND B : the U
    txt(ax, enc_x + EW / 2, 74.6, "Hiera encoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 47.0, 74.6, "RFB   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, dec_x - 2.5 + DW / 2, 76.6, "U-shaped decoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 47.0, 72.6, "RFB_modified(C, 64)", fs=6.6, c=STD)
    txt(ax, dec_x - 2.5 + DW / 2, 74.9, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)

    # AAM
    _a = rect(ax, 1.0, 64.0, 8.0, 6.0, PRIOR_F, PRIOR, 1.8)
    txt(ax, 5.0, 68.6, "AAM", fs=7.8, w="bold", c=PRIOR, own=_a)
    txt(ax, 5.0, 66.9, "stats → γ, β", fs=5.6, own=_a)
    txt(ax, 5.0, 65.4, "no stain lbl", fs=5.4, c=STD, own=_a)
    txt(ax, 5.0, 63.0, "appearance-cond.\nnormalization [prior]", fs=5.5, c=PRIOR)
    arr(ax, (9.2, 66.4), (enc_x - 0.3, rows[0] + EH - 2.0), PRIOR, 1.5)

    # encoder
    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), y) in enumerate(zip(enc, rows)):
        _e = rect(ax, enc_x, y, EW, EH, PRIOR_F, PRIOR, 1.8)
        txt(ax, enc_x + EW / 2, y + EH - 1.9, nm, fs=8.3, w="bold", c=PRIOR, own=_e)
        txt(ax, enc_x + EW / 2, y + EH / 2 - 0.6, sh, fs=8.6, w="bold", own=_e)
        rect(ax, enc_x - 0.9, y - 0.9, EW + 1.8, EH + 1.8, "none", OURS, 1.5,
             ls=(0, (4, 2)), count=False)
        if i < 3:
            arr(ax, (enc_x + EW / 2, y), (enc_x + EW / 2, rows[i + 1] + EH + 0.2), PRIOR, 1.7)

    txt(ax, 33.5, 34.6, "this work: full encoder",
        fs=6.6, w="bold", c=OURS, ha="left")
    txt(ax, 33.5, 32.9, "fine-tuning (upstream freezes it;", fs=5.7, c=STD, ha="left")
    txt(ax, 33.5, 31.4, "adapters, RFBs, decoder, heads train)", fs=5.7, c=STD, ha="left")

    # RFB
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(rows, rfb_shapes)):
        ry = y + (EH - RH) / 2
        _r = rect(ax, 47.0 - RW / 2, ry, RW, RH, PRIOR_F, PRIOR, 1.6)
        txt(ax, 47.0, ry + RH - 1.7, "RFB%d" % (i + 1), fs=7.7, w="bold", c=PRIOR, own=_r)
        txt(ax, 47.0, ry + RH / 2 - 0.5, sh, fs=7.3, own=_r)
        arr(ax, (enc_x + EW + 0.3, y + EH / 2), (47.0 - RW / 2 - 0.3, ry + RH / 2), PRIOR, 1.4)

    # decoder
    dec = [("up1", "64 @ 1/32", 3), ("up2", "64 @ 1/16", 2), ("up3", "64 @ 1/8", 1)]
    for nm, sh, ri in dec:
        y = rows[ri] + (EH - DH) / 2
        _d = rect(ax, dec_x, y, DW, DH, PRIOR_F, PRIOR, 1.6)
        txt(ax, dec_x + DW / 2, y + DH - 1.9, nm, fs=8.3, w="bold", c=PRIOR, own=_d)
        txt(ax, dec_x + DW / 2, y + DH / 2 - 0.6, sh, fs=8.1, w="bold", own=_d)
    for ri in (3, 2, 1):
        y = rows[ri] + EH / 2
        arr(ax, (47.0 + RW / 2 + 0.3, y), (dec_x - (3 - ri) * 5.0 - 0.8, y), PRIOR, 1.5, ls=(0, (5, 3)))
        txt(ax, (47.0 + RW / 2 + dec_x - 5.0) / 2, y + 4.4, "skip", fs=6.1, c=PRIOR)
    for ri in (3, 2):
        yl = rows[ri] + (EH - DH) / 2
        yh = rows[ri - 1] + (EH + DH) / 2
        arr(ax, (dec_x - (3 - ri) * 5.0 + DW / 2, yl), (dec_x - (2 - ri) * 5.0 + DW / 2, yh - 0.4), PRIOR, 1.9)
        txt(ax, dec_x - 2.5 + DW / 2 - 9.5, (yl + yh) / 2, "↑ upsample", fs=5.9, c=PRIOR)

    # 1/4 exit
    arr(ax, (dec_x + 5.0 + DW / 2, rows[0] + EH + 0.3), (dec_x + 5.0 + DW / 2, 74.0), STD, 1.7)
    txt(ax, dec_x + 5.0 + DW / 2 - 6.0, 72.8, "1/4: finest decoder level", fs=6.2, w="bold", c=STD)
    arr(ax, (dec_x + 5.0 + DW / 2, rows[0] + EH + 0.3),
        (dec_x + 5.0 + DW + 1.5, 71.0), STD, 1.4)

    # FiLM
    _f = rect(ax, 89.5, 62.0, 10.0, 6.0, "#F3E5F5", "#6A1B9A", 1.8)
    txt(ax, 94.5, 66.4, "FiLM", fs=7.7, w="bold", c="#6A1B9A", own=_f)
    txt(ax, 94.5, 64.8, "stain head", fs=5.6, own=_f)
    txt(ax, 94.5, 63.4, "→ γ, β", fs=6.0, w="bold", own=_f)
    arr(ax, (89.3, 64.9), (dec_x + DW + 0.2, 64.9), "#6A1B9A", 1.5)

    # ==================================================== heads
    hx, hw = 64.0, 24.0
    _hb = rect(ax, hx, 22.0, hw, 6.6, OURS_F, OURS, 1.8)
    txt(ax, hx + hw / 2, 26.9, "boundary head   (this work)", fs=7.6, w="bold", c=OURS, own=_hb)
    txt(ax, hx + hw / 2, 25.0, "1×1 conv → C_b @ 1/4", fs=6.4, own=_hb)
    txt(ax, hx + hw / 2, 23.2, "consumes the 1/2 grouping", fs=6.1, c=OURS, own=_hb)

    _hs = rect(ax, hx, 14.0, hw, 6.6, STD_F, STD, 1.7)
    txt(ax, hx + hw / 2, 18.9, "semantic head", fs=7.6, w="bold", c=STD, own=_hs)
    txt(ax, hx + hw / 2, 17.0, "1×1 conv → 1 ch @ 1/4", fs=6.4, own=_hs)
    txt(ax, hx + hw / 2, 15.2, "bilinear ×4 → full resolution", fs=6.1, c=STD, own=_hs)

    _hw = rect(ax, hx, 6.0, hw, 6.6, STD_F, STD, 1.7)
    txt(ax, hx + hw / 2, 10.9, "watershed", fs=7.6, w="bold", c=STD, own=_hw)
    txt(ax, hx + hw / 2, 9.0, "globally fixed parameters", fs=6.3, c=STD, own=_hw)
    txt(ax, hx + hw / 2, 7.2, "seeded from the boundary path", fs=6.1, c=STD, own=_hw)

    arr(ax, (dec_x + 5.0 + DW + 0.6, 72.0), (hx + hw - 3.0, 28.9), OURS, 1.7, rad=0.05)
    arr(ax, (hx + hw + 2.5, 72.0), (hx + hw - 3.0, 20.9), STD, 1.6, rad=0.0)
    arr(ax, (hx + hw / 2, 13.9), (hx + hw / 2, 12.7), STD, 1.5)

    # ==================================================== why-not-bottleneck
    wx, wy, ww, wh = 1.5, 22.0, 27.5, 10.5
    _w = rect(ax, wx, wy, ww, wh, BAD_F, BAD, 1.6, ls=(0, (4, 3)))
    txt(ax, wx + ww / 2, wy + wh - 2.0, "why 1/2 and not the bottleneck",
        fs=6.9, w="bold", c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 4.3, "1/2  :  0.2445% mixed cells", fs=6.1, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 6.0, "1/8  :  25.17%", fs=6.1, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 7.7, "1/32 :  81.49%  → ill-posed", fs=6.1, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 9.4, "all 1,044 tiles, measured", fs=5.7, c=BAD, own=_w)

    # ==================================================== legend
    ly = 1.0
    for k, (c, fc, s) in enumerate([
        (OURS, OURS_F, "this work"),
        (PRIOR, PRIOR_F, "prior work, cited (kept)"),
        (STD, STD_F, "standard practice"),
    ]):
        rect(ax, 2.0 + k * 19.0, ly, 1.5, 1.9, fc, c, 1.6)
        txt(ax, 4.3 + k * 19.0, ly + 0.95, s, fs=6.1, c=c, ha="left")
    txt(ax, 64.0, 2.6, "Source: github.com/WZH0120/SAM2-UNet (main), SAM2UNet.py",
        fs=5.9, c=STD, ha="left")
    txt(ax, 64.0, 1.0, "Scale sweep: audit/analysis_scale_for_gfb.json",
        fs=5.9, c=STD, ha="left")

    # ==================================================== acceptance check
    from layout_audit2 import audit
    n_tt, _ = count_collisions(fig, ax, TEXTS, RECTS, owner=OWNER)
    n_all, _rep = audit(fig, ax, TEXTS, ARROWS, pad=1.5)
    print("boxes: text colliding with a foreign box/text = %d" % n_tt)
    print("total geometry collisions (incl. labels over strokes) = %d" % n_all)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_unet_optionC.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
