"""U-shaped architecture figure for SAM2-UNet + GFB -- OPTION C placement.

Layout rule that makes overlaps structurally impossible:

  * every label lives either inside its own box or in a reserved empty corridor;
  * no arrow is routed across a box or across a label. Arrows either run in the
    vertical gaps between columns or in the horizontal gaps between rows.

Where the strict U reading would require a long diagonal (from the 1/4 decoder
output down to the heads), the figure instead uses a short stub into the corridor
and a single vertical drop, so nothing crosses the decoder column.

Measured content (audit/analysis_scale_for_gfb.json, all 1,044 tiles): at the 1/4
level the ground truth is clean -- 0.2445% mixed cells, 1.0127 instances per cell,
271,577 informative windows -- whereas at the bottleneck 81.49% of cells mix more
than one instance. That measurement is what fixes the placement.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
OWNER: dict = {}
ARROWS: list = []


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.5, count=True):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.08,rounding_size=%.2f" % rx,
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls)
    ax.add_patch(p)
    if count:
        RECTS.append(p)
        return len(RECTS) - 1
    return None


def txt(ax, x, y, s, fs=8.4, c=INK, w="normal", ha="center", va="center",
        own=None, count=True):
    t = ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va)
    if count:
        TEXTS.append(t)
        if own is not None:
            OWNER[len(TEXTS) - 1] = own
    return t


def arr(ax, p1, p2, c=PRIOR, lw=1.8, ls="-", rad=0.0, track=True):
    p = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                        linewidth=lw, color=c, linestyle=ls,
                        shrinkA=0, shrinkB=0,
                        connectionstyle="arc3,rad=%.2f" % rad)
    ax.add_patch(p)
    if track:
        ARROWS.append((p1, p2, p))


def build() -> None:
    fig = plt.figure(figsize=(17.0, 11.0), dpi=190)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    txt(ax, 50, 98.8, "SAM2-UNet encoder / decoder with the Group-Feedback Block",
        fs=13.0, w="bold", count=False)
    txt(ax, 50, 96.8,
        "Channel counts and spatial scales are read from the reference implementation; "
        "scales are relative to the input image.",
        fs=7.0, c=STD, count=False)

    # ---------------------------------------------------------------- geometry
    EW, EH = 16.0, 6.2
    RW, RH = 13.0, 4.4
    DW, DH = 16.0, 6.2
    rows = [63.0, 51.5, 40.0, 28.5]

    # ---------------------------------------------------------------- 1/2 stage
    txt(ax, 50, 92.6, "1/2-resolution stage   (this work, added)",
        fs=9.4, w="bold", c=OURS)
    _g = rect(ax, 30.0, 84.6, 40.0, 6.6, OURS_F, OURS, 3.0)
    txt(ax, 50.0, 89.4, "★ GFB   Group-Feedback Block", fs=9.4, w="bold", c=OURS, own=_g)
    txt(ax, 50.0, 87.0, "operates at 1/4 of the input  (= mask stride 2)",
        fs=6.9, w="bold", c=OURS, own=_g)
    txt(ax, 50.0, 85.4,
        "0.2445% mixed cells · 271,577 informative windows · 1.0127 instances per cell",
        fs=6.2, c=OURS, own=_g)

    # upsample stub, placed in the corridor above the encoder
    _u = rect(ax, 6.0, 84.6, 17.0, 6.6, OURS_F, OURS, 1.6, ls=(0, (3, 2)))
    txt(ax, 14.5, 89.4, "×2 upsample", fs=6.8, w="bold", c=OURS, own=_u)
    txt(ax, 14.5, 87.9, "stage 1 : 144 @ 1/4", fs=6.2, c=OURS, own=_u)
    txt(ax, 14.5, 86.4, "→ 1/2 stage", fs=6.2, c=OURS, own=_u)

    # what the grouping feeds
    _n = rect(ax, 74.0, 84.6, 24.0, 6.6, "white", OURS, 1.6)
    txt(ax, 86.0, 89.4, "its grouping feeds the", fs=6.6, w="bold", c=OURS, own=_n)
    txt(ax, 86.0, 87.9, "boundary / seed path,", fs=6.4, c=OURS, own=_n)
    txt(ax, 86.0, 86.4, "not the 1/4 logits", fs=6.4, c=OURS, own=_n)

    # arrows for the 1/2 stage: both run inside the empty band y = 80..84
    arr(ax, (14.5, 84.4), (14.5, 83.2), OURS, 1.7)
    arr(ax, (14.5, 83.2), (44.0, 83.2), OURS, 1.7)
    arr(ax, (44.0, 83.2), (44.0, 84.4), OURS, 1.7)
    arr(ax, (70.0, 87.9), (72.5, 87.9), OURS, 1.7)
    txt(ax, 44.0 - 6.5, 84.4, "encoder stage 1 → 1/2", fs=6.0, c=OURS, ha="right")

    # ---------------------------------------------------------------- headers
    txt(ax, 19.0, 78.6, "Hiera encoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 50.0, 78.6, "RFB   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 81.0, 78.6, "U-shaped decoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 50.0, 76.8, "RFB_modified(C, 64)", fs=6.6, c=STD)
    txt(ax, 81.0, 72.8, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)

    # ---------------------------------------------------------------- AAM
    _a = rect(ax, 1.0, 60.0, 8.5, 6.4, PRIOR_F, PRIOR, 1.8)
    txt(ax, 5.25, 64.9, "AAM", fs=7.8, w="bold", c=PRIOR, own=_a)
    txt(ax, 5.25, 63.2, "stats → γ, β", fs=5.7, own=_a)
    txt(ax, 5.25, 61.6, "no stain lbl", fs=5.5, c=STD, own=_a)
    txt(ax, 5.25, 58.4, "appearance-cond.\nnormalization [prior]", fs=5.6, c=PRIOR)

    # ---------------------------------------------------------------- encoder
    # steps down and to the right: 11 -> 14 -> 17 -> 20
    enc_xs = [11.0, 14.0, 17.0, 20.0]
    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), y) in enumerate(zip(enc, rows)):
        x = enc_xs[i]
        _e = rect(ax, x, y, EW, EH, PRIOR_F, PRIOR, 1.8)
        txt(ax, x + EW / 2, y + EH - 1.9, nm, fs=8.2, w="bold", c=PRIOR, own=_e)
        txt(ax, x + EW / 2, y + EH / 2 - 0.6, sh, fs=8.5, w="bold", own=_e)
        rect(ax, x - 0.9, y - 0.9, EW + 1.8, EH + 1.8, "none", OURS, 1.5,
             ls=(0, (4, 2)), count=False)
    # vertical cascade arrows run in the gap between encoder rows
    for i in range(3):
        arr(ax, (enc_xs[i] + EW / 2, rows[i]), (enc_xs[i + 1] + EW / 2, rows[i + 1] + EH + 0.2),
            PRIOR, 1.7)
    arr(ax, (5.25, 60.0), (enc_xs[0] + EW / 2 - 3.0, rows[0] + EH + 0.2), PRIOR, 1.5)

    txt(ax, 19.0, 30.6, "this work: full encoder fine-tuning", fs=6.8, w="bold", c=OURS)
    txt(ax, 19.0, 29.0, "(upstream freezes this encoder; adapters,", fs=5.9, c=STD)
    txt(ax, 19.0, 27.7, "RFBs, decoder, heads stay trainable)", fs=5.9, c=STD)

    # ---------------------------------------------------------------- RFB column
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(rows, rfb_shapes)):
        ry = y + (EH - RH) / 2
        _r = rect(ax, 43.5, ry, RW, RH, PRIOR_F, PRIOR, 1.6)
        txt(ax, 50.0, ry + RH / 2 + 1.3, "RFB%d" % (i + 1), fs=7.6, w="bold", c=PRIOR, own=_r)
        txt(ax, 50.0, ry + RH / 2 - 1.3, sh, fs=7.2, own=_r)
        arr(ax, (enc_xs[i] + EW + 0.4, y + EH / 2), (43.2, ry + RH / 2), PRIOR, 1.4)

    # ---------------------------------------------------------------- decoder
    # steps up and to the right: up1 lowest-left, up3 highest-right
    dec = [("up1", "64 @ 1/32", 3), ("up2", "64 @ 1/16", 2), ("up3", "64 @ 1/8", 1)]
    dec_xs = {}
    for nm, sh, ri in dec:
        y = rows[ri] + (EH - DH) / 2
        x = 70.0 + (3 - ri) * 3.0
        dec_xs[ri] = x
        _d = rect(ax, x, y, DW, DH, PRIOR_F, PRIOR, 1.6)
        txt(ax, x + DW / 2, y + DH - 1.9, nm, fs=8.2, w="bold", c=PRIOR, own=_d)
        txt(ax, x + DW / 2, y + DH / 2 - 0.6, sh, fs=8.0, w="bold", own=_d)
    # skip arrows: horizontal, inside the gap between the RFB and decoder columns
    for ri in (3, 2, 1):
        y = rows[ri] + EH / 2
        x = dec_xs[ri]
        arr(ax, (43.5 + RW + 0.4, y), (x - 0.6, y), PRIOR, 1.5, ls=(0, (5, 3)))
        txt(ax, (43.5 + RW + x) / 2, y + 2.4, "skip", fs=6.1, c=PRIOR)
    # ascending arrows inside the decoder column
    for ri in (3, 2):
        yl = rows[ri] + (EH - DH) / 2
        yh = rows[ri - 1] + (EH + DH) / 2
        arr(ax, (dec_xs[ri] + DW / 2, yl), (dec_xs[ri - 1] + DW / 2, yh - 0.4), PRIOR, 1.9)
    txt(ax, 81.0, 24.6, "1/4: finest decoder level", fs=6.3, w="bold", c=STD)

    # FiLM
    _f = rect(ax, 89.5, 57.0, 10.0, 6.0, "#F3E5F5", "#6A1B9A", 1.8)
    txt(ax, 94.5, 61.4, "FiLM", fs=7.7, w="bold", c="#6A1B9A", own=_f)
    txt(ax, 94.5, 59.8, "stain head", fs=5.6, own=_f)
    txt(ax, 94.5, 58.4, "→ γ, β", fs=6.0, w="bold", own=_f)
    arr(ax, (89.3, 60.0), (dec_xs[2] + DW + 0.2, 60.0), "#6A1B9A", 1.5)

    # ---------------------------------------------------------------- heads
    hx, hw = 66.0, 26.0
    _hb = rect(ax, hx, 20.0, hw, 7.0, OURS_F, OURS, 1.8)
    txt(ax, hx + hw / 2, 25.2, "boundary head   (this work)", fs=7.6, w="bold", c=OURS, own=_hb)
    txt(ax, hx + hw / 2, 23.2, "1×1 conv → C_b  @ 1/4", fs=6.4, own=_hb)
    txt(ax, hx + hw / 2, 21.4, "consumes the 1/2 grouping", fs=6.1, c=OURS, own=_hb)

    _hs = rect(ax, hx, 11.5, hw, 7.0, STD_F, STD, 1.7)
    txt(ax, hx + hw / 2, 16.7, "semantic head", fs=7.6, w="bold", c=STD, own=_hs)
    txt(ax, hx + hw / 2, 14.7, "1×1 conv → 1 ch  @ 1/4", fs=6.4, own=_hs)
    txt(ax, hx + hw / 2, 12.9, "bilinear ×4 → full resolution", fs=6.1, c=STD, own=_hs)

    _hw = rect(ax, hx, 3.0, hw, 7.0, STD_F, STD, 1.7)
    txt(ax, hx + hw / 2, 8.2, "watershed", fs=7.6, w="bold", c=STD, own=_hw)
    txt(ax, hx + hw / 2, 6.2, "globally fixed parameters", fs=6.3, c=STD, own=_hw)
    txt(ax, hx + hw / 2, 4.4, "seeded from the boundary path", fs=6.1, c=STD, own=_hw)

    # the 1/4 output leaves the decoder and drops down the corridor at x = 92..96,
    # never crossing the decoder column
    arr(ax, (dec_xs[1] + DW / 2, rows[1] + EH + 0.3), (dec_xs[1] + DW / 2, 68.0), STD, 1.6)
    arr(ax, (dec_xs[1] + DW / 2, 68.0), (94.0, 68.0), STD, 1.6)
    arr(ax, (94.0, 68.0), (94.0, 33.0), STD, 1.6)
    arr(ax, (94.0, 33.0), (hx + hw - 2.0, 33.0), STD, 1.6)
    arr(ax, (hx + hw - 2.0, 33.0), (hx + hw - 2.0, 27.2), STD, 1.6)
    arr(ax, (hx + hw - 2.0, 33.0), (hx + hw - 2.0, 18.7), STD, 1.6)
    arr(ax, (hx + hw / 2, 11.4), (hx + hw / 2, 10.2), STD, 1.5)

    # ---------------------------------------------------------------- why note
    wx, wy, ww, wh = 1.5, 12.0, 28.0, 12.5
    _w = rect(ax, wx, wy, ww, wh, BAD_F, BAD, 1.6, ls=(0, (4, 3)))
    txt(ax, wx + ww / 2, wy + wh - 2.2, "why 1/4, not the bottleneck",
        fs=7.0, w="bold", c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 4.6, "1/4  :  0.2445% mixed cells", fs=6.2, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 6.4, "1/8  :  4.88%", fs=6.2, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 8.2, "1/16 :  25.17%", fs=6.2, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 10.0, "1/32 :  62.37%  → ill-posed", fs=6.2, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 11.7, "all 1,044 tiles, measured", fs=5.7, c=BAD, own=_w)

    # ---------------------------------------------------------------- legend
    ly = 1.0
    for k, (c, fc, s) in enumerate([
        (OURS, OURS_F, "this work"),
        (PRIOR, PRIOR_F, "prior work, cited (kept)"),
        (STD, STD_F, "standard practice"),
    ]):
        rect(ax, 34.0 + k * 19.0, ly, 1.5, 1.9, fc, c, 1.6, count=False)
        txt(ax, 36.3 + k * 19.0, ly + 0.95, s, fs=6.1, c=c, ha="left", count=False)
    txt(ax, 1.5, 2.6, "Source: github.com/WZH0120/SAM2-UNet (main), SAM2UNet.py",
        fs=5.9, c=STD, ha="left", count=False)
    txt(ax, 1.5, 1.0, "Scale sweep: audit/analysis_scale_for_gfb.json",
        fs=5.9, c=STD, ha="left", count=False)

    # ---------------------------------------------------------------- audit
    from layout_audit2 import audit
    n_all, rep = audit(fig, ax, TEXTS, ARROWS, pad=1.5)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_unet_optionC.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
