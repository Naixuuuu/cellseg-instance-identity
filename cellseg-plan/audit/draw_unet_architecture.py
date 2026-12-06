"""U-shaped architecture figure for SAM2-UNet + GFB, with the conditioning
modules and an explicit architectural-innovation callout (layout v4).

Structural values are read from the reference implementation
(github.com/WZH0120/SAM2-UNet, main, SAM2UNet.py). Three corrections established
by that source and annotated in the figure:

  * up4 = Up(128, 64) is declared but NEVER called in forward()
  * the RFB fusion convolution is 3x3, not 1x1
  * upstream freezes only the ORIGINAL encoder; adapters, RFBs, decoder and heads
    remain trainable

Provenance marking: [ours] GFB and the corrected evaluator / source-group
protocol; [prior] appearance-conditioned normalization, stain-conditioned FiLM,
Hiera encoder, decoder, stratified sampling -- all kept in the architecture but
attributed; [standard] input adaptation, heads, watershed.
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


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.45):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.10,rounding_size=%.2f" % rx,
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                linestyle=ls))


def txt(ax, x, y, s, fs=8.4, c=INK, w="normal", ha="center", va="center"):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va)


def arrow(ax, p1, p2, c=PRIOR, lw=1.8, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle="arc3,rad=%.2f" % rad))


def build() -> None:
    fig = plt.figure(figsize=(17.4, 11.0), dpi=185)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    txt(ax, 45, 98.3, "SAM2-UNet encoder / decoder with the Group-Feedback Block (GFB)",
        fs=13, w="bold")
    txt(ax, 45, 96.0,
        "Encoder/decoder configuration read from the reference implementation; "
        "conditioning modules kept and attributed to prior work",
        fs=7.6, c=STD)

    # ================================================== geometry
    EW, EH = 14.0, 8.2
    RW, RH = 12.0, 6.6
    DW, DH = 12.5, 8.2
    ys = [75.0, 64.5, 54.0, 43.5]

    enc_x = [11.0, 16.0, 21.0, 26.0]
    rfb_x = 43.0
    dec_right = [79.0, 74.0, 69.0]
    ds_x = 80.5

    txt(ax, enc_x[0] + EW / 2 + 3.5, 87.0, "Hiera encoder  (SAM2 backbone)",
        fs=10.3, w="bold", c=PRIOR)
    txt(ax, enc_x[0] + EW / 2 + 3.5, 85.1, "each block wrapped by an Adapter",
        fs=7.0, c=STD)
    txt(ax, rfb_x + RW / 2, 87.0, "RFB bottleneck per level", fs=10.3, w="bold", c=PRIOR)
    txt(ax, rfb_x + RW / 2, 85.1, "RFB_modified(C, 64) → 64 ch", fs=7.0, c=STD)
    txt(ax, 70.0, 87.0, "U-shaped decoder", fs=10.3, w="bold", c=PRIOR)
    txt(ax, 70.0, 85.1, "up1 / up2 / up3 = Up(128, 64)", fs=7.0, c=STD)

    # ---------------------------------------------- input path + AAM  [prior]
    rect(ax, 0.8, 85.5, 9.6, 5.2, STD_F, STD, 1.5)
    txt(ax, 5.6, 88.0, "raw image", fs=7.2, w="bold")
    txt(ax, 5.6, 86.3, "1–3 ch, u8/u16", fs=6.0, c=STD)

    rect(ax, 0.8, 78.5, 9.6, 5.2, STD_F, STD, 1.5)
    txt(ax, 5.6, 81.1, "input adapt.", fs=7.0, w="bold")
    txt(ax, 5.6, 79.4, "float; 1→3 ch", fs=6.0, c=STD)
    arrow(ax, (5.6, 85.4), (5.6, 83.8), STD, 1.4)

    rect(ax, 0.8, 70.6, 9.6, 6.4, PRIOR_F, PRIOR, 1.9)
    txt(ax, 5.6, 75.4, "AAM", fs=8.4, w="bold", c=PRIOR)
    txt(ax, 5.6, 73.6, "image stats", fs=6.2)
    txt(ax, 5.6, 72.2, "→ γ, β", fs=6.6, w="bold")
    txt(ax, 5.6, 71.1, "no stain labels", fs=5.9, c=STD)
    arrow(ax, (5.6, 78.4), (5.6, 77.2), PRIOR, 1.4)
    txt(ax, 5.6, 68.9, "appearance-conditioned\nnormalization  [prior]", fs=6.0, c=PRIOR)
    arrow(ax, (10.6, 73.7), (enc_x[0] + EW / 2, ys[0] + EH / 2 + 1.0), PRIOR, 1.5)

    # ---------------------------------------------- encoder column
    enc = [("Stage 1", "144 @ 1/4"), ("Stage 2", "288 @ 1/8"),
           ("Stage 3", "576 @ 1/16"), ("Stage 4", "1152 @ 1/32")]
    for i, ((nm, sh), x, y) in enumerate(zip(enc, enc_x, ys)):
        rect(ax, x, y, EW, EH, PRIOR_F, PRIOR, 1.8)
        txt(ax, x + EW / 2, y + EH - 2.1, nm, fs=8.5, w="bold", c=PRIOR)
        txt(ax, x + EW / 2, y + EH / 2 - 0.7, sh, fs=9.1, w="bold")
        txt(ax, x + EW / 2, y + 1.5, "Hiera stage + Adapter", fs=6.1, c=STD)
        rect(ax, x - 0.9, y - 0.9, EW + 1.8, EH + 1.8, "none", OURS, 1.5, ls=(0, (4, 2)))
        if i < 3:
            arrow(ax, (x + EW / 2, y), (enc_x[i + 1] + EW / 2, ys[i + 1] + EH + 0.2))

    txt(ax, 20.0, 36.6, "this work: full encoder fine-tuning", fs=7.2, w="bold", c=OURS)
    txt(ax, 20.0, 34.9, "(upstream freezes this encoder; adapters,", fs=6.2, c=STD)
    txt(ax, 20.0, 33.5, "RFBs, decoder and heads stay trainable)", fs=6.2, c=STD)

    # ---------------------------------------------- RFB column
    rfb_shapes = ["64 @ 1/4", "64 @ 1/8", "64 @ 1/16", "64 @ 1/32"]
    for i, (y, sh) in enumerate(zip(ys, rfb_shapes)):
        ry = y + (EH - RH) / 2
        rect(ax, rfb_x, ry, RW, RH, PRIOR_F, PRIOR, 1.6)
        txt(ax, rfb_x + RW / 2, ry + RH - 1.9, "RFB$_{%d}$" % (i + 1), fs=8.1, w="bold", c=PRIOR)
        txt(ax, rfb_x + RW / 2, ry + RH / 2 - 0.5, sh, fs=7.7)
        txt(ax, rfb_x + RW / 2, ry + 1.3, "→ 64 ch", fs=6.3, c=STD)
        arrow(ax, (enc_x[i] + EW + 0.3, y + EH / 2), (rfb_x - 0.3, ry + RH / 2), PRIOR, 1.5)

    # ---------------------------------------------- decoder column
    dec = [("up3", "64 @ 1/4"), ("up2", "64 @ 1/8"), ("up1", "64 @ 1/16")]
    for j, ((nm, sh), right, y) in enumerate(zip(dec, dec_right, ys[:3])):
        x = right - DW
        dy = y + (EH - DH) / 2
        rect(ax, x, dy, DW, DH, PRIOR_F, PRIOR, 1.6)
        txt(ax, x + DW / 2, dy + DH - 1.9, nm, fs=8.5, w="bold", c=PRIOR)
        txt(ax, x + DW / 2, dy + DH / 2 - 0.6, sh, fs=7.9, w="bold")
        txt(ax, x + DW / 2, dy + 1.4, "Up(128, 64)", fs=6.5)
        arrow(ax, (rfb_x + RW + 0.3, ys[j] + EH / 2),
              (x - 0.3, dy + DH / 2), PRIOR, 1.4, ls=(0, (5, 3)))
        txt(ax, (rfb_x + RW + x) / 2, ys[j] + EH / 2 + 2.0, "skip", fs=6.3, c=PRIOR)

    for j in (2, 1):
        arrow(ax, (dec_right[j] - DW / 2, ys[j] + (EH - DH) / 2),
              (dec_right[j - 1] - DW / 2, ys[j - 1] + (EH + DH) / 2 - 0.4),
              PRIOR, 1.7, rad=-0.10)

    # FiLM modulation of the decoder  [prior]
    rect(ax, 49.5, 50.0, 10.0, 6.2, "#F3E5F5", "#6A1B9A", 1.9)
    txt(ax, 54.5, 54.9, "FiLM", fs=8.3, w="bold", c="#6A1B9A")
    txt(ax, 54.5, 53.2, "stain head", fs=6.2)
    txt(ax, 54.5, 51.7, "→ embed → γ, β", fs=6.2, w="bold")
    txt(ax, 54.5, 48.4, "stain-conditioned\nmodulation  [prior]", fs=6.0, c="#6A1B9A")
    arrow(ax, (59.6, 53.1), (dec_right[1] - DW - 0.3, ys[1] + EH / 2 + 1.5), "#6A1B9A", 1.6)

    # ---------------------------------------------- bottleneck: RFB4 + GFB
    r4y = ys[3] + (EH - RH) / 2
    arrow(ax, (rfb_x + RW + 0.3, r4y + RH / 2), (rfb_x + RW + 2.4, r4y + RH / 2), PRIOR, 1.5)

    gx, gy, gw, gh = 57.0, 31.5, 32.0, 13.5
    rect(ax, gx, gy, gw, gh, OURS_F, OURS, 3.0)
    txt(ax, gx + gw / 2, gy + gh - 2.7, "★ GFB   Group-Feedback Block   (this work)",
        fs=10.0, w="bold", c=OURS)
    for k, (s, c) in enumerate([
        ("2×2 window → 15 joint partition classes (K4)", INK),
        ("within-group feature averaging → re-predict", INK),
        ("overlapping-window consistency (self-supervised)", INK),
        ("attached at 1/2 resolution (A=2): 0.2445% mixed cells,", OURS),
        ("271,577 informative windows, 1.0127 instances per cell", OURS),
    ]):
        txt(ax, gx + gw / 2, gy + gh - 5.6 - k * 2.2, s, fs=6.9, c=c)

    arrow(ax, (rfb_x + RW + 2.6, r4y + RH / 2), (gx - 0.3, gy + gh / 2 + 2.0), PRIOR, 1.7)
    arrow(ax, (dec_right[2] - DW / 2, ys[2] + (EH - DH) / 2),
          (gx + gw / 2 - 5.0, gy + gh + 0.3), OURS, 2.3)

    # ---------------------------------------------- heads
    hy = 19.5
    for x, nm, l1, l2, c, fc, w in [
        (55.5, "semantic head", "1×1 conv → 1 ch @ 1/4", "bilinear ×4 → full res", STD, STD_F, 15.5),
        (72.5, "boundary head", "1×1 conv → C_b ch", "this work · C_b unspecified", OURS, OURS_F, 15.5),
    ]:
        rect(ax, x, hy, w, 8.2, fc, c, 1.8)
        txt(ax, x + w / 2, hy + 5.9, nm, fs=8.5, w="bold", c=c)
        txt(ax, x + w / 2, hy + 3.7, l1, fs=6.9)
        txt(ax, x + w / 2, hy + 1.7, l2, fs=6.3, c=STD)
    arrow(ax, (gx + 6.5, gy), (61.0, hy + 8.4), STD, 1.7)
    arrow(ax, (gx + gw - 6.5, gy), (80.0, hy + 8.4), OURS, 1.9)

    # deep supervision taps: own column at the far right
    for right, y_lvl, tag in ((dec_right[2], ys[2], "side1"),
                              (dec_right[1], ys[1], "side2")):
        byy = y_lvl + (EH - DH) / 2
        rect(ax, ds_x, byy + 1.2, 17.0, 5.4, STD_F, STD, 1.3)
        txt(ax, ds_x + 8.5, byy + 4.9, "%s  1×1 conv" % tag, fs=6.4)
        txt(ax, ds_x + 8.5, byy + 2.6,
            "1 @ 1/16, ×16" if tag == "side1" else "1 @ 1/8, ×8", fs=6.2, c=STD)
        arrow(ax, (right + 0.2, byy + DH / 2), (ds_x - 0.2, byy + 3.9), STD, 1.2)

    # ---------------------------------------------- bottom row
    by = 2.8
    rect(ax, 0.8, by, 26.0, 9.4, STD_F, STD, 1.5, ls=(0, (3, 4)))
    txt(ax, 13.8, by + 7.8, "upstream declaration, inactive here", fs=7.4, w="bold", c=STD)
    txt(ax, 13.8, by + 5.7, "up4 = Up(128, 64) is declared but", fs=6.3, c=STD)
    txt(ax, 13.8, by + 4.3, "never called in forward() → no fourth", fs=6.3, c=STD)
    txt(ax, 13.8, by + 2.9, "upsampling step, no output tensor", fs=6.3, c=STD)

    rect(ax, 28.0, by, 32.0, 9.4, "white", PRIOR, 1.5)
    txt(ax, 44.0, by + 7.8, "RFB_modified(C, 64): four branches", fs=7.4, w="bold", c=PRIOR)
    for k, s in enumerate([
        "B0 1×1 · B1 1×1→1×3→3×1→3×3 (dil 3)",
        "B2 …(dil 5) · B3 1×1→1×7→7×1→3×3 (dil 7)",
        "concat 4×64=256 → 3×3 conv+BN → 64;  residual 1×1, ReLU",
    ]):
        txt(ax, 29.3, by + 5.9 - k * 1.9, s, fs=6.1, ha="left")
    txt(ax, 29.3, by + 1.1, "correction: fusion is 3×3 (not 1×1)",
        fs=6.1, w="bold", c=OURS, ha="left")

    rect(ax, 0.8, 17.5, 58.0, 9.4, "white", "#6A1B9A", 1.5)
    txt(ax, 29.8, 25.3, "training-side components (no inference cost)",
        fs=7.4, w="bold", c="#6A1B9A")
    for k, s in enumerate([
        "· stratified sampling: stain-balanced + gradient/density strata  [prior]",
        "· supervision: semantic mask (main) + boundary/distance from instance mask",
        "· mixed supervision is disclosed; not semantic-only",
    ]):
        txt(ax, 2.1, 23.2 - k * 1.9, s, fs=6.1, ha="left")

    # ---------------------------------------------- architectural innovation
    ix, iy, iw, ih = 61.5, 2.8, 37.8, 13.4
    rect(ax, ix, iy, iw, ih, INNOV_F, INNOV, 2.6)
    txt(ax, ix + iw / 2, iy + ih - 2.5, "architectural innovation  (highlighted)",
        fs=9.5, w="bold", c=INNOV)
    txt(ax, ix + iw / 2, iy + ih - 5.3,
        "the grouping prediction is fed back into the features,", fs=7.1, c=INK)
    txt(ax, ix + iw / 2, iy + ih - 7.2,
        "and the prediction is repeated", fs=7.1, c=INK)
    txt(ax, ix + iw / 2, iy + 3.6,
        "features → predict → re-average within groups → features → predict",
        fs=6.4, c=INNOV, w="bold")
    txt(ax, ix + iw / 2, iy + 1.6,
        "a loop: the network reshapes its own input representation",
        fs=6.2, c=INNOV)
    arrow(ax, (ix + 6.0, iy + ih), (gx + gw - 4.0, gy - 0.3), INNOV, 2.0, ls=(0, (6, 3)))

    # ---------------------------------------------- legend
    ly = 0.4
    for k, (c, fc, s) in enumerate([
        (OURS, OURS_F, "this work"),
        (PRIOR, PRIOR_F, "prior work, cited (kept in the architecture)"),
        (STD, STD_F, "standard practice"),
        (INNOV, INNOV_F, "architectural innovation"),
    ]):
        rect(ax, 1.5 + k * 22.0, ly, 1.6, 2.0, fc, c, 1.7)
        txt(ax, 3.9 + k * 22.0, ly + 1.0, s, fs=6.4, c=c, ha="left")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_unet_architecture.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
