"""Focus figure: the architectural innovation -- the loop (layout v2).

One job only: make it obvious that the network's own grouping prediction is fed
back into its input representation and the prediction is repeated. Placed next to
the conventional one-way path so the difference is visible at a glance.

Companion to fig_unet_architecture (the U-shaped structural figure).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

LOOP, LOOP_F = "#8A3FA0", "#F5EAF9"
GREY, GREY_F = "#59616A", "#F5F5F5"
WARN, WARN_F = "#8A5A1E", "#FFF6E5"
INK = "#172635"


def rect(ax, x, y, w, h, fc, ec, lw=1.7, ls="-", rx=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.14,rounding_size=%.2f" % rx,
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                linestyle=ls))


def txt(ax, x, y, s, fs=9, c=INK, w="normal", ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, style=style)


def arr(ax, p1, p2, c=INK, lw=2.0, ls="-", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms,
                                 linewidth=lw, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle="arc3,rad=%.2f" % rad))


def build() -> None:
    fig = plt.figure(figsize=(15.6, 7.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    txt(ax, 50, 97.0, "The architectural innovation: a loop, not a one-way path",
        fs=14, w="bold")
    txt(ax, 50, 93.4,
        "Conventional semantic-to-instance pipelines predict once and hand the result to post-processing.",
        fs=8.6, c=GREY)
    txt(ax, 50, 90.4,
        "Here the grouping prediction is fed back into the features, and the prediction is repeated.",
        fs=8.6, c=LOOP, w="bold")

    # ==================================================== LEFT: conventional
    lx, lwd = 2.5, 32.0
    txt(ax, lx + lwd / 2, 84.0, "conventional pipeline", fs=11, w="bold", c=GREY)
    txt(ax, lx + lwd / 2, 81.2, "(one-way, no feedback)", fs=8, c=GREY, style="italic")

    steps = [
        (69.0, "features  F"),
        (56.5, "predict per-pixel / per-pair"),
        (44.0, "post-processing (threshold, watershed)"),
        (31.5, "instances"),
    ]
    for y, s in steps:
        rect(ax, lx, y, lwd, 8.2, GREY_F, GREY, 1.7)
        txt(ax, lx + lwd / 2, y + 4.1, s, fs=8.6)
    for i in range(len(steps) - 1):
        arr(ax, (lx + lwd / 2, steps[i][0]), (lx + lwd / 2, steps[i + 1][0] + 8.4), GREY, 1.8)

    cx0 = lx + lwd + 4.5
    ax.plot([cx0, cx0], [33.0, 71.0], color="#C0C0C0", linewidth=1.5, linestyle=(0, (4, 4)))
    ax.add_patch(Circle((cx0, 52.0), 2.4, facecolor="white",
                        edgecolor="#C0C0C0", linewidth=1.5, zorder=5))
    ax.plot([cx0 - 1.3, cx0 + 1.3], [50.7, 53.3], color="#C0C0C0", linewidth=1.8, zorder=6)
    txt(ax, cx0, 47.2, "no\nfeedback", fs=7.0, c="#9A9A9A")

    txt(ax, lx + lwd / 2, 23.0,
        "the grouping decision happens OUTSIDE the network;\n"
        "nothing the network computes is changed by it",
        fs=7.6, c=GREY, style="italic")

    ax.plot([41.5, 41.5], [18.0, 86.0], color="#D0D5DA", linewidth=1.4)

    # ==================================================== RIGHT: the loop
    txt(ax, 71.0, 84.0, "this work: a closed loop", fs=11, w="bold", c=LOOP)

    bw, bh = 15.5, 10.5
    p1 = (54.5, 68.0)
    p2 = (72.5, 68.0)
    p3 = (72.5, 54.5)
    p4 = (54.5, 54.5)
    labels = [
        "1  features  F",
        "2  predict a 15-class joint\npartition per 2x2 window",
        "3  re-average features\nwithin the predicted groups",
        "4  predict again  ->  output",
    ]
    for (x, y), lab in zip((p1, p2, p3, p4), labels):
        rect(ax, x, y, bw, bh, LOOP_F, LOOP, 2.6)
        txt(ax, x + bw / 2, y + bh / 2, lab, fs=7.7, w="bold", c=LOOP)

    arr(ax, (p1[0] + bw, p1[1] + bh / 2), (p2[0], p2[1] + bh / 2), LOOP, 3.0, ms=18)
    arr(ax, (p2[0] + bw / 2, p2[1]), (p3[0] + bw / 2, p3[1] + bh), LOOP, 3.0, ms=18)
    arr(ax, (p3[0], p3[1] + bh / 2), (p4[0] + bw, p4[1] + bh / 2), LOOP, 3.0, ms=18)
    arr(ax, (p4[0], p4[1] + bh / 2), (p1[0], p1[1] + bh / 2), LOOP, 3.4, rad=0.60, ms=20)
    txt(ax, p1[0] - 7.2, (p1[1] + p4[1]) / 2 + bh / 2, "FEEDBACK",
        fs=8.2, w="bold", c=LOOP)



    # ---- lower half of the right panel, explicit non-overlapping bands ----
    # band 1: core statement
    rect(ax, 46.5, 38.0, 41.0, 12.6, "white", LOOP, 2.0)
    txt(ax, 67.0, 47.2,
        "features -> predict -> re-average within groups -> features -> predict",
        fs=8.0, w="bold", c=LOOP)
    txt(ax, 67.0, 41.8,
        "the network's own output reshapes the representation\n"
        "on which its next prediction is made",
        fs=7.6, c=INK)

    # band 2: the hypothesis
    txt(ax, 67.0, 33.4,
        "what this buys (a hypothesis, not a result): a wrong grouping mixes\n"
        "dissimilar features and leaves a locally inconsistent representation",
        fs=7.0, c=GREY)

    # band 3: the consistency term is a LOSS, not a forward step in the loop
    rect(ax, 49.0, 21.0, 37.0, 8.0, "#FFF6E5", "#8A5A1E", 1.7, ls=(0, (4, 3)))
    txt(ax, 67.5, 26.9, "NOT a step in this loop", fs=7.6, w="bold", c="#8A5A1E")
    txt(ax, 67.5, 24.4, "overlapping-window consistency is a training LOSS,", fs=6.5, c="#8A5A1E")
    txt(ax, 67.5, 22.4, "evaluated on the output, after the forward pass", fs=6.5, c="#8A5A1E")

    # band 4: what is not claimed
    rect(ax, 46.5, 4.0, 41.0, 12.5, WARN_F, WARN, 1.8, ls=(0, (5, 3)))
    txt(ax, 67.0, 13.4, "WHAT IS NOT CLAIMED", fs=8.6, w="bold", c=WARN)
    txt(ax, 67.0, 8.6,
        "correction is not guaranteed;  global consistency is not proved;\n"
        "the measured upper bound on the gain over a parameter-free\n"
        "structural rule is small (see the paper)",
        fs=7.0, c=WARN)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_loop_innovation.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
