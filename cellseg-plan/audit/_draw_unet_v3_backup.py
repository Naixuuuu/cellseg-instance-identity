"""True U-shaped architecture figure for SAM2-UNet + GFB  (layout v3).

Structural values are read from the reference implementation
(github.com/WZH0120/SAM2-UNet, main, SAM2UNet.py). Three corrections established
by the source and annotated in the figure:

  * up4 = Up(128, 64) is declared but NEVER called in forward()
  * the RFB fusion convolution is 3x3, not 1x1
  * upstream freezes only the ORIGINAL encoder; adapters, RFBs, decoder and heads
    remain trainable

Layout: three columns forming a U. Encoder descends on the left, the RFB column
sits in the middle, the decoder ascends on the right, the bottleneck pair (RFB4 +
GFB) is at the bottom, and the U valley holds the upstream-default note.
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

REF, REF_F = "#28649A", "#EDF3F9"
WORK, WORK_F = "#17613D", "#E6F2E9"
DEF, DEF_F = "#59616A", "#F5F5F5"
INK = "#172635"


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.45):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.10,rounding_size=%.2f" % rx,
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                linestyle=ls))


def txt(ax, x, y, s, fs=8.4, c=INK, w="normal", ha="center", va="center"):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va)


def arrow(ax, p1, p2, c=REF, lw=1.8, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle="arc3,rad=%.2f" % rad))


def build() -> None:
    fig = plt.figure(figsize=(16.0, 9.0), dpi=190)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    txt(ax, 50, 98.0, "SAM2-UNet encoder / decoder with the Group-Feedback Block (GFB)",
        fs=13, w="bold")
    txt(ax, 50, 95.6,
        "Encoder and decoder configuration read from the reference implementation "
        "(channel counts and upsampling factors from its source, not estimated)",
        fs=7.8, c=DEF)

    # ============================================================ geometry
    EW, EH = 15.0, 8.6                      # encoder block
    RW, RH = 13.0, 7.0                      # RFB block
    DW, DH = 14.0, 8.6                      # decoder block
    ys = [76.0, 65.0, 54.0, 43.0]           # top y of each U level

    enc_x = [3.0, 9.0, 15.0, 21.0]          # left edges, descending
    rfb_x = 45.0
    dec_x = [83.0, 77.0, 71.0, 65.0]        # right edges base; block left = base - DW

    # headings
    txt(ax, enc_x[0] + EW / 2 + 4.0, 90.4, "Hiera encoder  (SAM2 backbone)",
        fs=10.5, w="bold", c=REF)
    txt(ax, enc_x[0] + EW / 2 + 4.0, 88.4, "each block wrapped by an Adapter",
        fs=7.4, c=DEF)
    txt(ax, rfb_x + RW / 2, 90.4, "RFB bottleneck per level", fs=10.5, w="bold", c=REF)
    txt(ax, rfb_x + RW / 2, 88.4, "RFB_modified(C, 64) → 64 ch", fs=7.4, c=DEF)
    txt(ax, 77.0, 90.4, "U-shaped decoder", fs=10.5, w="bold", c=REF)
    txt(ax, 77.0, 88.4, "up1 / up2 / up3  =  Up(128, 64)", fs=7.4, c=DEF)

    # ============================================================ encoder column
    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), x, y) in enumerate(zip(enc, enc_x, ys)):
        rect(ax, x, y, EW, EH, REF_F, REF, 1.8)
        txt(ax, x + EW / 2, y + EH - 2.2, nm, fs=8.8, w="bold", c=REF)
        txt(ax, x + EW / 2, y + EH / 2 - 0.9, sh, fs=9.4, w="bold")
        txt(ax, x + EW / 2, y + 1.6, "Hiera stage + Adapter", fs=6.4, c=DEF)
        rect(ax, x - 0.9, y - 0.9, EW + 1.8, EH + 1.8, "none", WORK, 1.5, ls=(0, (4, 2)))
        if i < 3:
            arrow(ax, (x + EW / 2, y), (enc_x[i + 1] + EW / 2, ys[i + 1] + EH + 0.2))

    # input
    rect(ax, 3.0, 84.4, 12.0, 4.6, "#EAF1F8", REF, 1.5)
    txt(ax, 9.0, 86.7, "input  3 @ 1/1", fs=7.4, w="bold")
    arrow(ax, (9.0, 84.3), (enc_x[0] + EW / 2, ys[0] + EH + 0.2))

    txt(ax, 20.0, 36.0, "this work: full encoder fine-tuning",
        fs=7.8, w="bold", c=WORK)
    txt(ax, 20.0, 33.9, "(upstream freezes this encoder; adapters,", fs=6.8, c=DEF)
    txt(ax, 20.0, 32.2, "RFBs, decoder and heads stay trainable)", fs=6.8, c=DEF)

    # ============================================================ RFB column
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(ys, rfb_shapes)):
        ry = y + (EH - RH) / 2
        rect(ax, rfb_x, ry, RW, RH, REF_F, REF, 1.6)
        txt(ax, rfb_x + RW / 2, ry + RH - 2.0, "RFB$_{%d}$" % (i + 1), fs=8.4, w="bold", c=REF)
        txt(ax, rfb_x + RW / 2, ry + RH / 2 - 0.6, sh, fs=8.0)
        txt(ax, rfb_x + RW / 2, ry + 1.4, "→ 64 ch", fs=6.6, c=DEF)
        arrow(ax, (enc_x[i] + EW + 0.3, y + EH / 2), (rfb_x - 0.3, ry + RH / 2), REF, 1.5)

    # ============================================================ decoder column
    # up3 (shallowest) top, up2, up1, then GFB at the bottleneck
    dec = [("up3", "64 @ 1/4"), ("up2", "64 @ 1/8"), ("up1", "64 @ 1/16")]
    for j, ((nm, sh), base, y) in enumerate(zip(dec, dec_x[:3], ys[:3])):
        x = base - DW
        dy = y + (EH - DH) / 2
        rect(ax, x, dy, DW, DH, REF_F, REF, 1.6)
        txt(ax, x + DW / 2, dy + DH - 2.0, nm, fs=8.8, w="bold", c=REF)
        txt(ax, x + DW / 2, dy + DH / 2 - 0.7, sh, fs=8.4, w="bold")
        txt(ax, x + DW / 2, dy + 1.5, "Up(128, 64)", fs=6.8)
        # skip: RFB at the same level feeds this Up
        arrow(ax, (rfb_x + RW + 0.3, ys[j] + EH / 2),
              (x - 0.3, dy + DH / 2), REF, 1.4, ls=(0, (5, 3)))
        txt(ax, (rfb_x + RW + x) / 2, ys[j] + EH / 2 + 2.2, "skip", fs=6.6, c=REF)

    # the decoder descends, so the data flow goes UP the chain: up1 -> up2 -> up3
    arrow(ax, (dec_x[2] - DW / 2, ys[2] + (EH - DH) / 2),
          (dec_x[1] - DW / 2, ys[1] + (EH + DH) / 2), REF, 1.7, rad=-0.10)
    arrow(ax, (dec_x[1] - DW / 2, ys[1] + (EH - DH) / 2),
          (dec_x[0] - DW / 2, ys[0] + (EH + DH) / 2), REF, 1.7, rad=-0.10)

    # ============================================================ bottleneck: RFB4 + GFB
    by = 41.0
    r4y = ys[3] + (EH - RH) / 2
    arrow(ax, (rfb_x + RW + 0.3, r4y + RH / 2), (rfb_x + RW + 3.0, r4y + RH / 2), REF, 1.5)

    gx, gy, gw, gh = 61.0, 33.5, 36.0, 13.5
    rect(ax, gx, gy, gw, gh, WORK_F, WORK, 2.8)
    txt(ax, gx + gw / 2, gy + gh - 2.6, "★ GFB   Group-Feedback Block   (this work)",
        fs=10.5, w="bold", c=WORK)
    for k, (s, c) in enumerate([
        ("2×2 window → 15 joint partition classes (K4 reading)", INK),
        ("within-group feature averaging → re-predict (2 passes)", INK),
        ("overlapping-window consistency, self-supervised", INK),
        ("input: the 64 @ 1/4 decoder feature", WORK),
    ]):
        txt(ax, gx + gw / 2, gy + gh - 5.6 - k * 2.3, s, fs=7.2, c=c)

    # RFB4 -> GFB
    arrow(ax, (rfb_x + RW + 3.2, r4y + RH / 2), (gx - 0.3, gy + gh / 2 + 1.5), REF, 1.7)
    # up1 -> GFB (bottleneck-level seed)
    arrow(ax, (dec_x[2] - DW / 2, ys[2] + (EH - DH) / 2),
          (gx + gw / 2 - 6.0, gy + gh + 0.3), WORK, 2.2)

    # ============================================================ heads
    hy = 20.5
    heads = [
        (60.0, "semantic head", "1×1 conv → 1 ch @ 1/4", "bilinear ×4 → full res", REF),
        (78.5, "boundary head", "1×1 conv → C_b ch", "this work; C_b unspecified", WORK),
    ]
    for x, nm, l1, l2, c in heads:
        w = 17.0
        fc = WORK_F if c == WORK else REF_F
        rect(ax, x, hy, w, 8.2, fc, c, 1.8)
        txt(ax, x + w / 2, hy + 5.8, nm, fs=8.8, w="bold", c=c)
        txt(ax, x + w / 2, hy + 3.7, l1, fs=7.2)
        txt(ax, x + w / 2, hy + 1.7, l2, fs=6.6, c=DEF)
    arrow(ax, (gx + 8.0, gy), (66.0, hy + 8.4), REF, 1.7)
    arrow(ax, (gx + gw - 8.0, gy), (85.0, hy + 8.4), WORK, 1.9)

    # deep supervision from up1 / up2
    # deep supervision taps: drawn to the right of the decoder column
    for x_base, y_lvl, s in ((dec_x[2], ys[2], "side1  1×1 conv  1 @ 1/16  ×16"),
                             (dec_x[1], ys[1], "side2  1×1 conv  1 @ 1/8   ×8")):
        bx = x_base + 0.8
        byy = y_lvl + (EH - DH) / 2
        rect(ax, bx, byy - 0.2, 15.0, 4.6, REF_F, REF, 1.4)
        txt(ax, bx + 7.5, byy + 2.1, s, fs=6.3)
        arrow(ax, (x_base, byy + DH / 2), (bx - 0.2, byy + 2.1), REF, 1.1)

    # ============================================================ U valley note
    rect(ax, 3.0, 5.6, 35.0, 8.6, DEF_F, DEF, 1.6, ls=(0, (3, 4)))
    txt(ax, 20.5, 12.4, "declared upstream but inactive here", fs=8, w="bold", c=DEF)
    txt(ax, 20.5, 9.9, "up4 = Up(128, 64) is declared but never called in forward()",
        fs=6.9, c=DEF)
    txt(ax, 20.5, 7.8, "→ no fourth upsampling step, no connected output tensor",
        fs=6.9, c=DEF)

    # ============================================================ RFB detail box
    rect(ax, 41.0, 5.6, 55.5, 12.6, "white", REF, 1.6)
    txt(ax, 68.5, 16.2, "RFB_modified(C, 64): four parallel branches",
        fs=8.6, w="bold", c=REF)
    for k, s in enumerate([
        "B0: 1×1      B1: 1×1 → 1×3 → 3×1 → 3×3 (dilation 3)",
        "B2: 1×1 → 1×5 → 5×1 → 3×3 (dilation 5)      B3: 1×1 → 1×7 → 7×1 → 3×3 (dilation 7)",
        "concat 4×64 = 256 → 3×3 conv + BN → 64;     residual: 1×1 conv + BN (C → 64), then ReLU",
    ]):
        txt(ax, 42.5, 13.6 - k * 2.4, s, fs=6.8, ha="left")
    txt(ax, 42.5, 7.2,
        "source correction: the fusion convolution is 3×3 (an earlier draft stated 1×1)",
        fs=6.8, w="bold", c=WORK, ha="left")

    # ============================================================ legend
    ly = 1.4
    for k, (c, fc, s) in enumerate([
        (REF, REF_F, "from the reference implementation"),
        (WORK, WORK_F, "this work"),
        (DEF, DEF_F, "upstream default / inactive declaration"),
    ]):
        rect(ax, 3.0 + k * 23.0, ly, 1.8, 2.2, fc, c, 1.7)
        txt(ax, 5.6 + k * 23.0, ly + 1.1, s, fs=7.0, c=c, ha="left")

    txt(ax, 50, 0.2,
        "Source: github.com/WZH0120/SAM2-UNet (main), SAM2UNet.py. "
        "Labels give channels @ spatial scale relative to the input; block sizes are schematic.",
        fs=6.4, c=DEF)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_unet_architecture.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
