"""Architecture figure -- A2 placement (corrected scale convention).

Decided architecture
--------------------
    up3  (64 ch @ 1/4)  -- main path, UNCHANGED --> semantic head --> watershed
                        -- side path ----------> GFB --> boundary head --> seeds

The module is side-attached, so the main forward path is untouched and the baseline
comparison stays valid. The attachment level is the decoder's finest feature
(64 @ 1/4), which corresponds to mask aggregation A = 4 because the input image and
the instance mask share a resolution (both 256x256 in the demo data): 4.8816% mixed
cells, 1.1730 instances per cell, 181,769 informative windows over all 1,044 tiles
(audit/analysis_scale_for_gfb.json).

The earlier revision of this figure used A = s/2 and therefore labelled 1/4 as
"mask stride 2" with the A=2 numbers; that was wrong by one level and is corrected
here. See audit/更正2-合并实例数与尺度口径.md.

Decoder wiring (verified against the reference implementation): three Up blocks,
up1 @ 1/16 -> up2 @ 1/8 -> up3 @ 1/4. The fourth Up in the reference source is
declared but never called, so it is not drawn.

Layout rule: arrows run only inside empty corridors. The finished figure is
machine-checked for text/box and arrow/box overlaps before it is accepted.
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
PURP, PURP_F = "#6A1B9A", "#F3E5F5"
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
    fig = plt.figure(figsize=(17.0, 10.6), dpi=190)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    txt(ax, 50, 98.8, "SAM2-UNet encoder / decoder with the Group-Feedback Block",
        fs=13, w="bold", count=False)
    txt(ax, 50, 96.9,
        "The module is side-attached: the semantic head still reads up3 directly, "
        "so the main forward path is unchanged.",
        fs=7.2, c=STD, count=False)

    # ---------------------------------------------------------------- geometry
    EW, EH = 15.5, 6.4
    RW, RH = 13.0, 6.4
    DW, DH = 15.5, 6.4
    rows = [78.0, 67.0, 56.0, 45.0]
    scale_lbl = ["1/4", "1/8", "1/16", "1/32"]

    for y, s in zip(rows, scale_lbl):
        ax.plot([8.5, 96.0], [y + EH / 2, y + EH / 2],
                color="#E4E8EC", linewidth=1.0, zorder=0)
        txt(ax, 3.0, y + EH / 2, s, fs=8.0, w="bold", c="#9AA3AB")

    # ---------------------------------------------------------------- headers
    txt(ax, 17.0, 90.4, "Hiera encoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 49.5, 90.4, "RFB   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 78.0, 90.4, "U-shaped decoder   [prior]", fs=9.6, w="bold", c=PRIOR)
    txt(ax, 49.5, 88.6, "RFB_modified(C, 64)  →  64 ch", fs=6.6, c=STD)
    txt(ax, 78.0, 88.6, "up1 / up2 / up3 = Up(128, 64)", fs=6.6, c=STD)

    # ---------------------------------------------------------------- AAM
    _a = rect(ax, 1.2, 76.2, 8.0, 10.6, PRIOR_F, PRIOR, 1.8)
    txt(ax, 5.2, 85.3, "AAM", fs=7.6, w="bold", c=PRIOR, own=_a)
    txt(ax, 5.2, 83.3, "image stats", fs=5.4, own=_a)
    txt(ax, 5.2, 81.7, "→ γ, β", fs=5.8, w="bold", own=_a)
    txt(ax, 5.2, 80.2, "no stain labels", fs=5.1, c=STD, own=_a)
    txt(ax, 5.2, 78.4, "appearance-cond.", fs=5.0, c=PRIOR, own=_a)
    txt(ax, 5.2, 77.3, "normalization [prior]", fs=5.0, c=PRIOR, own=_a)

    # ---------------------------------------------------------------- encoder
    enc_xs = [9.5, 12.5, 15.5, 18.5]
    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), y) in enumerate(zip(enc, rows)):
        x = enc_xs[i]
        _e = rect(ax, x, y, EW, EH, PRIOR_F, PRIOR, 1.8)
        txt(ax, x + EW / 2, y + EH / 2 + 1.3, nm, fs=8.0, w="bold", c=PRIOR, own=_e)
        txt(ax, x + EW / 2, y + EH / 2 - 1.3, sh, fs=8.2, w="bold", own=_e)
        # NOTE: the dashed green envelope used to mark "full encoder fine-tuning".
        # Our runs freeze the encoder (upstream default), so it is not marked as ours.
    for i in range(3):
        arr(ax, (enc_xs[i] + 2.4, rows[i]), (enc_xs[i + 1] + 2.4, rows[i + 1] + EH + 0.2),
            PRIOR, 1.6)
    arr(ax, (8.5, 81.2), (enc_xs[0] + 1.5, rows[0] + EH + 0.2), PRIOR, 1.4)
    txt(ax, 17.0, 40.6, "encoder frozen in our runs", fs=6.6, w="bold", c=STD)
    txt(ax, 17.0, 39.0, "(upstream default; adapters, RFBs, decoder", fs=5.7, c=STD)
    txt(ax, 17.0, 37.7, "and heads stay trainable)", fs=5.7, c=STD)

    # ---------------------------------------------------------------- RFB column
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(rows, rfb_shapes)):
        _r = rect(ax, 43.0, y, RW, RH, PRIOR_F, PRIOR, 1.6)
        txt(ax, 49.5, y + RH / 2 + 1.3, "RFB%d" % (i + 1), fs=7.5, w="bold", c=PRIOR, own=_r)
        txt(ax, 49.5, y + RH / 2 - 1.3, sh, fs=7.1, own=_r)
        arr(ax, (enc_xs[i] + EW + 0.4, y + EH / 2), (42.8, y + RH / 2), PRIOR, 1.4)

    # ---------------------------------------------------------------- decoder
    # up1 @ 1/16 -> up2 @ 1/8 -> up3 @ 1/4, one column, no staircase
    dec = [("up3", "64 @ 1/4", 0), ("up2", "64 @ 1/8", 1), ("up1", "64 @ 1/16", 2)]
    DX = 70.0
    for nm, sh, ri in dec:
        _d = rect(ax, DX, rows[ri], DW, DH, PRIOR_F, PRIOR, 1.6)
        txt(ax, DX + DW / 2, rows[ri] + DH / 2 + 1.3, nm, fs=8.0, w="bold", c=PRIOR, own=_d)
        txt(ax, DX + DW / 2, rows[ri] + DH / 2 - 1.3, sh, fs=7.8, w="bold", own=_d)

    # same-level skips: RFB1->up3, RFB2->up2, RFB3->up1
    for ri in (0, 1, 2):
        y = rows[ri] + EH / 2
        arr(ax, (43.0 + RW + 0.4, y), (DX - 0.6, y), PRIOR, 1.5, ls=(0, (5, 3)))
        txt(ax, (43.0 + RW + DX) / 2, y + 2.6, "skip", fs=6.0, c=PRIOR)
    # main input to up1: RFB4 @ 1/32, upsampled x2
    arr(ax, (43.0 + RW + 0.4, rows[3] + EH / 2), (DX - 0.6, rows[2] + 1.4), PRIOR, 1.5)
    txt(ax, 64.0, 52.6, "×2 up", fs=6.0, c=PRIOR)
    # ascending arrows between consecutive decoder blocks
    for lower, upper in ((2, 1), (1, 0)):
        arr(ax, (DX + DW / 2, rows[lower] + DH), (DX + DW / 2, rows[upper]), PRIOR, 1.8)

    # FiLM in the empty 1/32 cell of the decoder column (dashed = modulation)
    _f = rect(ax, DX, rows[3], DW, DH, PURP_F, PURP, 1.6, ls=(0, (4, 2)))
    txt(ax, DX + DW / 2, rows[3] + DH / 2 + 1.2, "FiLM   [prior]", fs=6.8, w="bold", c=PURP, own=_f)
    txt(ax, DX + DW / 2, rows[3] + DH / 2 - 0.9, "stain → γ, β", fs=6.2, own=_f)
    arr(ax, (DX + DW / 2, rows[3] + DH + 0.2), (DX + DW / 2, rows[2] - 0.4), PURP, 1.4,
        ls=(0, (3, 2)))

    # ================================================================ A2 branch
    gx, gy, gw, gh = 30.0, 26.0, 44.0, 7.4
    _g = rect(ax, gx, gy, gw, gh, OURS_F, OURS, 3.0)
    txt(ax, gx + gw / 2, gy + gh - 2.0, "★ GFB   Group-Feedback Block", fs=8.8, w="bold", c=OURS, own=_g)
    txt(ax, gx + gw / 2, gy + gh - 4.3,
        "works at 1/4  =  mask aggregation A = 4", fs=6.8, w="bold", c=OURS, own=_g)
    txt(ax, gx + gw / 2, gy + 1.4,
        "4.8816% mixed cells · 1.1730 instances per cell · 181,769 informative windows",
        fs=6.0, c=OURS, own=_g)

    # side branch: up3 right edge -> right corridor -> down -> left -> GFB top
    arr(ax, (DX + DW + 0.2, rows[0] + 1.3), (87.0, rows[0] + 1.3), OURS, 2.0)
    arr(ax, (87.0, rows[0] + 1.3), (87.0, 36.0), OURS, 2.0)
    arr(ax, (87.0, 36.0), (72.0, 36.0), OURS, 2.0)
    arr(ax, (72.0, 36.0), (72.0, gy + gh + 0.3), OURS, 2.0)
    txt(ax, 57.0, 39.6, "side branch: the main path is untouched", fs=6.2, w="bold", c=OURS)
    txt(ax, 57.0, 38.0, "the semantic head still reads up3 directly", fs=6.2, c=STD)

    # main path: up3 -> semantic head (same row, far right)
    _hs = rect(ax, 88.5, 78.0, 11.0, 6.4, STD_F, STD, 1.7)
    txt(ax, 94.0, 82.6, "semantic head", fs=7.2, w="bold", c=STD, own=_hs)
    txt(ax, 94.0, 80.7, "1×1 conv → 1 ch @ 1/4", fs=5.8, own=_hs)
    txt(ax, 94.0, 79.2, "bilinear ×4", fs=5.6, c=STD, own=_hs)
    arr(ax, (DX + DW + 0.2, rows[0] + EH / 2), (88.3, rows[0] + EH / 2), STD, 1.8)

    # semantic head -> watershed (down the far-right corridor, then left)
    arr(ax, (94.0, 77.8), (94.0, 15.7), STD, 1.6)
    arr(ax, (94.0, 15.7), (80.2, 15.7), STD, 1.6)

    # GFB -> boundary head -> watershed
    _hb = rect(ax, 30.0, 12.4, 22.0, 6.6, OURS_F, OURS, 1.8)
    txt(ax, 41.0, 17.2, "boundary head   (this work)", fs=7.0, w="bold", c=OURS, own=_hb)
    txt(ax, 41.0, 15.2, "1×1 conv → C_b @ 1/4", fs=6.2, own=_hb)
    txt(ax, 41.0, 13.5, "feeds the seed path", fs=5.9, c=OURS, own=_hb)
    arr(ax, (41.0, gy - 0.3), (41.0, 19.2), OURS, 1.9)

    _hw = rect(ax, 58.0, 12.4, 22.0, 6.6, STD_F, STD, 1.7)
    txt(ax, 69.0, 17.2, "watershed", fs=7.2, w="bold", c=STD, own=_hw)
    txt(ax, 69.0, 15.2, "globally fixed parameters", fs=6.2, c=STD, own=_hw)
    txt(ax, 69.0, 13.5, "seeded from the boundary path", fs=5.9, c=STD, own=_hw)
    arr(ax, (52.2, 15.7), (57.8, 15.7), OURS, 1.6)

    # ---------------------------------------------------------------- why note
    wx, wy, ww, wh = 2.0, 11.0, 24.0, 16.4
    _w = rect(ax, wx, wy, ww, wh, BAD_F, BAD, 1.6, ls=(0, (4, 3)))
    txt(ax, wx + ww / 2, wy + wh - 1.9, "why 1/4, not coarser", fs=7.0, w="bold", c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 4.2, "1/2  :  0.2445%  (needs ×2 up)", fs=5.9, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 6.1, "1/4  :  4.8816%   ← chosen", fs=5.9, w="bold", c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 8.0, "1/8  :  25.17%", fs=5.9, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 9.9, "1/16 :  62.37%", fs=5.9, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 11.8, "1/32 :  81.49%  ill-posed", fs=5.9, c=BAD, own=_w)
    txt(ax, wx + ww / 2, wy + wh - 13.6, "mixed cells; all 1,044 tiles", fs=5.5, c=BAD, own=_w)

    # ---------------------------------------------------------------- legend
    for k, (c, fc, s) in enumerate([
        (OURS, OURS_F, "this work"),
        (PRIOR, PRIOR_F, "prior work, cited"),
        (STD, STD_F, "standard practice"),
    ]):
        rect(ax, 1.5 + k * 20.0, 1.2, 1.5, 1.9, fc, c, 1.6, count=False)
        txt(ax, 3.8 + k * 20.0, 2.15, s, fs=6.0, c=c, ha="left", count=False)
    txt(ax, 62.0, 2.15, "Source: github.com/WZH0120/SAM2-UNet (main), SAM2UNet.py",
        fs=5.5, c=STD, ha="left", count=False)
    txt(ax, 62.0, 4.0, "Scale sweep: audit/analysis_scale_for_gfb.json",
        fs=5.5, c=STD, ha="left", count=False)

    # ---------------------------------------------------------------- audit
    from layout_audit2 import audit
    n, _rep = audit(fig, ax, TEXTS, ARROWS, pad=1.2)
    print("layout audit: %d issues" % n)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_arch_A2.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
