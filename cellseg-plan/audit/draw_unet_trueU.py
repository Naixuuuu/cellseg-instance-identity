"""U-shaped architecture figure for SAM2-UNet + GFB  (true-U layout, v5).

Structural values read from the reference implementation
(github.com/WZH0120/SAM2-UNet, main, SAM2UNet.py).

Why this version exists: earlier layouts put the encoder and the decoder in two
parallel descending staircases, which reads as a flow diagram rather than a U.
Here the encoder descends on the LEFT, the bottleneck sits at the BOTTOM CENTRE,
and the decoder ascends on the RIGHT, so the silhouette reading order is
top-left -> bottom-centre -> top-right: the classic U.

Provenance: [ours] green, [prior] blue (kept, cited), [standard] grey,
[innovation] purple.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

OURS, OURS_F = "#17613D", "#E6F2E9"
PRIOR, PRIOR_F = "#28649A", "#EDF3F9"
STD, STD_F = "#59616A", "#F5F5F5"
INNOV, INNOV_F = "#8A3FA0", "#F5EAF9"
INK = "#172635"


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.10,rounding_size=%.2f" % rx,
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                linestyle=ls))


def txt(ax, x, y, s, fs=8.4, c=INK, w="normal", ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, style=style)


def arrow(ax, p1, p2, c=PRIOR, lw=1.8, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle="arc3,rad=%.2f" % rad))


def build() -> None:
    fig = plt.figure(figsize=(16.0, 11.2), dpi=190)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------------------------------------------------------- header
    txt(ax, 50, 98.0, "SAM2-UNet encoder / decoder with the Group-Feedback Block",
        fs=13.5, w="bold")
    txt(ax, 50, 95.6,
        "Encoder left, bottleneck bottom, decoder right.  Channel counts and spatial scales "
        "read from the reference implementation.",
        fs=7.6, c=STD)

    # ---------------------------------------------------------------- geometry
    EW, EH = 17.0, 8.4          # encoder block
    DW, DH = 17.0, 8.4          # decoder block
    LW = 11.5                   # level label column

    rows = [76.0, 67.0, 58.0, 49.0]      # top y of encoder rows (descending)
    enc_x = 11.5                          # encoder blocks aligned left
    dec_x = 71.5                          # decoder blocks aligned right

    # level labels down the middle
    for i, (y, r) in enumerate(zip(rows, ["1/4", "1/8", "1/16", "1/32"])):
        txt(ax, 50.0, y + EH / 2, r, fs=9.5, w="bold", c="#B0B0B0")

    # ================================================================ ENCODER
    txt(ax, enc_x + EW / 2, 88.6, "Hiera encoder   [prior]", fs=10.5, w="bold", c=PRIOR)
    txt(ax, enc_x + EW / 2, 86.4, "each block wrapped by an Adapter", fs=7.2, c=STD)

    # input path
    rect(ax, 1.0, 88.0, 8.4, 4.6, STD_F, STD, 1.4)
    txt(ax, 5.2, 90.3, "input", fs=7.2, w="bold")
    rect(ax, 1.0, 81.6, 8.4, 5.0, STD_F, STD, 1.4)
    txt(ax, 5.2, 84.1, "adapt.", fs=7.0, w="bold")
    txt(ax, 5.2, 82.4, "1→3 ch", fs=6.0, c=STD)
    arrow(ax, (5.2, 87.9), (5.2, 86.7), STD, 1.3)

    rect(ax, 1.0, 73.6, 8.4, 6.6, PRIOR_F, PRIOR, 1.8)
    txt(ax, 5.2, 78.4, "AAM", fs=8.2, w="bold", c=PRIOR)
    txt(ax, 5.2, 76.6, "image stats", fs=6.0)
    txt(ax, 5.2, 75.2, "→ γ, β", fs=6.4, w="bold")
    txt(ax, 5.2, 74.0, "no stain lbl", fs=5.8, c=STD)
    arrow(ax, (5.2, 81.5), (5.2, 80.3), PRIOR, 1.3)
    txt(ax, 5.2, 71.7, "appearance-cond.\nnormalization [prior]", fs=5.8, c=PRIOR)
    arrow(ax, (9.6, 76.9), (enc_x - 0.3, rows[0] + EH - 2.0), PRIOR, 1.5)

    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), y) in enumerate(zip(enc, rows)):
        rect(ax, enc_x, y, EW, EH, PRIOR_F, PRIOR, 1.8)
        txt(ax, enc_x + EW / 2, y + EH - 2.1, nm, fs=8.6, w="bold", c=PRIOR)
        txt(ax, enc_x + EW / 2, y + EH / 2 - 0.8, sh, fs=9.0, w="bold")
        rect(ax, enc_x - 0.9, y - 0.9, EW + 1.8, EH + 1.8, "none", OURS, 1.5, ls=(0, (4, 2)))
        if i < 3:
            arrow(ax, (enc_x + EW / 2, y), (enc_x + EW / 2, rows[i + 1] + EH + 0.2), PRIOR, 1.8)

    txt(ax, enc_x + EW / 2, 44.6, "this work: full encoder fine-tuning", fs=7.2, w="bold", c=OURS)
    txt(ax, enc_x + EW / 2, 42.8, "(upstream keeps this encoder frozen;", fs=6.2, c=STD)
    txt(ax, enc_x + EW / 2, 41.4, "adapters, RFBs, decoder, heads trainable)", fs=6.2, c=STD)

    # ================================================================ RFB column
    txt(ax, 50.0, 88.6, "RFB   [prior]", fs=10.5, w="bold", c=PRIOR)
    txt(ax, 50.0, 86.4, "RFB_modified(C, 64)", fs=7.2, c=STD)

    RW, RH = 15.0, 6.4
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(rows, rfb_shapes)):
        ry = y + (EH - RH) / 2
        rect(ax, 50.0 - RW / 2, ry, RW, RH, PRIOR_F, PRIOR, 1.6)
        txt(ax, 50.0, ry + RH - 1.9, "RFB%d" % (i + 1), fs=8.0, w="bold", c=PRIOR)
        txt(ax, 50.0, ry + RH / 2 - 0.6, sh, fs=7.6)
        txt(ax, 50.0, ry + 1.3, "→ 64 ch", fs=6.2, c=STD)
        arrow(ax, (enc_x + EW + 0.3, y + EH / 2), (50.0 - RW / 2 - 0.3, ry + RH / 2), PRIOR, 1.4)

    # ================================================================ DECODER
    txt(ax, dec_x + DW / 2, 88.6, "U-shaped decoder   [prior]", fs=10.5, w="bold", c=PRIOR)
    txt(ax, dec_x + DW / 2, 86.4, "up1 / up2 / up3 = Up(128, 64)", fs=7.2, c=STD)

    # decoder occupies rows 1..3 (row index 3 is the bottleneck level)
    dec = [("up1", "64 @ 1/32", 3), ("up2", "64 @ 1/16", 2), ("up3", "64 @ 1/8", 1)]
    for nm, sh, ri in dec:
        y = rows[ri] + (EH - DH) / 2
        rect(ax, dec_x, y, DW, DH, PRIOR_F, PRIOR, 1.6)
        txt(ax, dec_x + DW / 2, y + DH - 2.1, nm, fs=8.6, w="bold", c=PRIOR)
        txt(ax, dec_x + DW / 2, y + DH / 2 - 0.8, sh, fs=8.4, w="bold")
        txt(ax, dec_x + DW / 2, y + 1.4, "Up(128, 64)", fs=6.4)

    # skip arrows: RFB at each level -> the decoder block at that level
    for ri in (3, 2, 1):
        y = rows[ri] + EH / 2
        arrow(ax, (50.0 + RW / 2 + 0.3, y), (dec_x - 0.3, y), PRIOR, 1.5, ls=(0, (5, 3)))
        txt(ax, (50.0 + RW / 2 + dec_x) / 2, y + 2.2, "skip", fs=6.4, c=PRIOR)

    # decoder ascends
    for ri in (3, 2):
        yl = rows[ri] + (EH - DH) / 2
        yh = rows[ri - 1] + (EH + DH) / 2
        arrow(ax, (dec_x + DW / 2, yl), (dec_x + DW / 2, yh - 0.4), PRIOR, 1.9)
        txt(ax, dec_x + DW / 2 + 9.5, (yl + yh) / 2, "↑ upsample", fs=6.2, c=PRIOR)

    # FiLM: modulation of the decoder
    rect(ax, dec_x + DW + 1.2, 55.0, 11.0, 6.4, "#F3E5F5", "#6A1B9A", 1.8)
    txt(ax, dec_x + DW + 6.7, 60.0, "FiLM", fs=8.2, w="bold", c="#6A1B9A")
    txt(ax, dec_x + DW + 6.7, 58.2, "stain head", fs=6.0)
    txt(ax, dec_x + DW + 6.7, 56.7, "→ γ, β", fs=6.4, w="bold")
    txt(ax, dec_x + DW + 6.7, 53.3, "modulation [prior]", fs=5.8, c="#6A1B9A")
    arrow(ax, (dec_x + DW + 1.0, 58.1), (dec_x + DW + 0.2, 58.1), "#6A1B9A", 1.5)

    # ================================================================ BOTTLENECK row: RFB4 + GFB
    by = 34.5
    bw, bh = 20.0, 12.0
    gx = 39.0
    rect(ax, gx, by, bw, bh, OURS_F, OURS, 2.8)
    txt(ax, gx + bw / 2, by + bh - 2.3, "★ GFB   (this work)", fs=9.6, w="bold", c=OURS)
    txt(ax, gx + bw / 2, by + bh - 4.9, "attached at 1/2 resolution  (A=2)", fs=7.0, w="bold", c=OURS)
    txt(ax, gx + bw / 2, by + bh - 7.4, "0.2445% mixed cells · 271,577 informative", fs=6.1, c=OURS)
    txt(ax, gx + bw / 2, by + bh - 9.2, "windows · 1.0127 instances per cell", fs=6.1, c=OURS)
    txt(ax, gx + bw / 2, by + 1.2, "input: upsample(stage 1) + up3, ×2", fs=6.1, c=STD)

    # RFB4 -> GFB ; RFB4 is at rows[3] in the middle column
    y4 = rows[3] + EH / 2
    arrow(ax, (50.0, rows[3] - 0.3), (50.0 - 4.0, by + bh + 0.3), PRIOR, 1.6, rad=0.25)
    # GFB -> decoder up1
    arrow(ax, (gx + bw + 0.3, by + bh / 2), (dec_x - 0.3, rows[3] + EH / 2), OURS, 2.0)

    # ================================================================ HEADS
    hy = 20.0
    for x, nm, l1, l2, c, fc in [
        (70.0, "semantic head", "1×1 conv → 1 ch @ 1/4", "bilinear ×4 → full res", STD, STD_F),
        (70.0 + 0.0, "", "", "", None, None),
    ][:1]:
        rect(ax, x, hy, 17.0, 7.6, fc, c, 1.7)
        txt(ax, x + 8.5, hy + 5.4, nm, fs=8.4, w="bold", c=c)
        txt(ax, x + 8.5, hy + 3.4, l1, fs=6.8)
        txt(ax, x + 8.5, hy + 1.6, l2, fs=6.2, c=STD)
    rect(ax, 70.0, hy - 10.0, 17.0, 7.6, OURS_F, OURS, 1.7)
    txt(ax, 78.5, hy - 4.6, "boundary head", fs=8.4, w="bold", c=OURS)
    txt(ax, 78.5, hy - 6.6, "1×1 conv → C_b ch", fs=6.8)
    txt(ax, 78.5, hy - 8.4, "this work; C_b unspecified", fs=6.2, c=STD)

    arrow(ax, (dec_x + DW / 2, rows[1] + (EH - DH) / 2), (78.5, hy + 7.8), STD, 1.7)
    arrow(ax, (dec_x + DW / 2 + 4.0, rows[1] + (EH - DH) / 2), (81.0, hy - 2.2), OURS, 1.8)

    # watershed
    rect(ax, 70.0, 5.0, 17.0, 6.4, STD_F, STD, 1.6)
    txt(ax, 78.5, 9.4, "watershed", fs=8.4, w="bold", c=STD)
    txt(ax, 78.5, 7.2, "globally fixed parameters", fs=6.2, c=STD)
    arrow(ax, (78.5, hy - 10.0), (78.5, 11.6), STD, 1.6)

    # why not the bottleneck (this is the measurement that moved the head)
    rect(ax, 71.5, 40.0, 26.0, 8.6, "#FDECEA", "#AD4141", 1.6, ls=(0, (4, 3)))
    txt(ax, 84.5, 47.2, "why not the bottleneck", fs=7.4, w="bold", c="#AD4141")
    txt(ax, 84.5, 45.0, "A=32: 81.49% of cells mix >1 instance", fs=6.2, c="#AD4141")
    txt(ax, 84.5, 43.3, "→ the question asked of the head", fs=6.2, c="#AD4141")
    txt(ax, 84.5, 41.7, "   is ill-posed, not merely noisy", fs=6.2, c="#AD4141")
    # ================================================================ INNOVATION panel
    ix, iy, iw, ih = 2.0, 5.0, 40.0, 30.0
    rect(ax, ix, iy, iw, ih, INNOV_F, INNOV, 2.6)
    txt(ax, ix + iw / 2, iy + ih - 2.6, "architectural innovation", fs=10.5, w="bold", c=INNOV)
    txt(ax, ix + iw / 2, iy + ih - 5.6,
        "the grouping prediction is fed back into the", fs=7.4, c=INK)
    txt(ax, ix + iw / 2, iy + ih - 7.6,
        "features, and the prediction is repeated", fs=7.4, c=INK)

    # the loop, drawn small but explicit
    cx, cy = ix + iw / 2, iy + 12.0
    r = 7.2
    nodes = [
        (cx - r, cy + r, "1  features"),
        (cx + r, cy + r, "2  predict"),
        (cx + r, cy - r, "3  re-average"),
        (cx - r, cy - r, "4  re-predict"),
    ]
    nb = 6.0
    for x, y, lab in nodes:
        rect(ax, x - nb, y - 1.9, 2 * nb, 3.8, "white", INNOV, 1.7)
        txt(ax, x, y, lab, fs=6.0, w="bold", c=INNOV)
    arrow(ax, (cx - r + nb, cy + r), (cx + r - nb, cy + r), INNOV, 1.8)
    arrow(ax, (cx + r, cy + r - 1.9), (cx + r, cy - r + 1.9), INNOV, 1.8)
    arrow(ax, (cx + r - nb, cy - r), (cx - r + nb, cy - r), INNOV, 1.8)
    arrow(ax, (cx - r, cy - r + 1.9), (cx - r, cy + r - 1.9), INNOV, 2.3)
    txt(ax, cx - r - 4.6, cy, "FEEDBACK", fs=6.2, w="bold", c=INNOV)

    txt(ax, ix + iw / 2, iy + 2.9,
        "a loop: the network reshapes the representation\n"
        "its next prediction is made on",
        fs=6.6, c=INNOV)

    # ================================================================ legend
    ly = 1.2
    for k, (c, fc, s) in enumerate([
        (OURS, OURS_F, "this work"),
        (PRIOR, PRIOR_F, "prior work, cited (kept)"),
        (STD, STD_F, "standard practice"),
        (INNOV, INNOV_F, "architectural innovation"),
    ]):
        rect(ax, 45.0 + k * 13.8, ly, 1.5, 1.9, fc, c, 1.6)
        txt(ax, 47.2 + k * 13.8, ly + 0.95, s, fs=6.0, c=c, ha="left")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_unet_trueU.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
