"""Two module-detail figures for the paper (layout-fixed version).

  fig_module_partition : joint-partition head -- 15 classes, edge
                         marginalisation, and the K4 reading.
  fig_module_average   : two passes, why re-averaging can revise a wrong
                         grouping, and the overlapping-window consistency signal.

All annotation text is placed OUTSIDE the rounded boxes so it cannot be clipped
by the box padding. English labels for paper inclusion.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

OURS = "#2E7D32"
PRIOR = "#1565C0"
BAD = "#C62828"
WARN = "#EF6C00"
GREY = "#616161"


def box(ax, x, y, w, h, txt, fc, ec, fs=9.5, lw=1.4, tc="black", pad=0.25):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=%.2f,rounding_size=0.6" % pad,
                                linewidth=lw, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc)


def note(ax, x, y, txt, col=GREY, fs=8.4, weight="normal", style="normal"):
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=col,
            weight=weight, style=style)


def arr(ax, p1, p2, col="#37474F", lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=col, linestyle=ls))


# ================================================================ figure 1
def module_partition() -> None:
    fig = plt.figure(figsize=(14.8, 7.0), dpi=200)
    gs = fig.add_gridspec(1, 3, wspace=0.13, left=0.02, right=0.985, top=0.86, bottom=0.05)

    # ---------------- (a)
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(a)  One 2$\\times$2 cell window, 15 possible partitions",
                 fontsize=10.5, pad=8)

    note(ax, 50, 95, "raster order:   0 1 / 2 3", fs=9)
    cell = 7.0
    for r in range(2):
        for c in range(2):
            ax.add_patch(Rectangle((43 + c * cell, 78 - r * cell), cell, cell,
                                   facecolor="#E3F2FD", edgecolor="black", linewidth=1.3))
    for k, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ax.text(43 + c * cell + cell / 2, 78 - r * cell + cell / 2, str(k),
                ha="center", va="center", fontsize=11)

    box(ax, 5, 56, 90, 10,
        "read as complete graph $K_4$\nall six pairs are adjacencies",
        "#E8F5E9", OURS, fs=9, lw=1.8)
    note(ax, 50, 52, "edges 0-1, 0-2, 1-3, 2-3  +  diagonals 0-3, 1-2", fs=8.2)

    box(ax, 5, 36, 90, 13,
        "partition count  =  Bell(4)  =  15\n"
        "1 of 4 blocks, 6 of 3 blocks,\n"
        "3 of 2+2, 4 of 3+1, 1 of 1 block",
        "#F3E5F5", "#6A1B9A", fs=8.8)
    note(ax, 50, 32, "each pair is declared same-instance in exactly 5 / 15 classes", fs=8.2)

    box(ax, 5, 10, 90, 18,
        "no class can express\n"
        "$a{=}b$  and  $b{=}c$  but  $a{\\neq}c$",
        "#E8F5E9", OURS, fs=10.5, lw=2.0)
    note(ax, 50, 5, "contradiction is unrepresentable,\nnot penalised by a loss",
         OURS, fs=8.4, style="italic")

    # ---------------- (b)
    ax = fig.add_subplot(gs[0, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(b)  Head output and edge marginalisation", fontsize=10.5, pad=8)

    box(ax, 5, 87, 90, 9, "features of the 4 cells  $\\rightarrow$  MLP",
        "#E3F2FD", PRIOR, fs=9.5)
    arr(ax, (50, 86.5), (50, 82))
    box(ax, 5, 72, 90, 10, "15 logits  $\\rightarrow$  softmax  $\\rightarrow$  $P(\\pi)$",
        "#FFF8E1", WARN, fs=10)
    note(ax, 50, 69.5, "Σ P(π) = 1", fs=9)

    arr(ax, (50, 71.5), (50, 70.5))
    box(ax, 5, 51, 90, 15,
        "edge marginal\n"
        "$q_{ij} \\;=\\; \\sum_{\\pi:\\; i,j \\;\\mathrm{same\\;block}} P(\\pi)$",
        "#E8F5E9", OURS, fs=9.5, lw=1.9)
    note(ax, 50, 46.5, "recovered edge probabilities\nare consistent by construction", OURS, fs=8.4)

    arr(ax, (50, 50.5), (50, 45.5))
    box(ax, 5, 24, 90, 18,
        "supervision: the single ground-truth class,\n"
        "obtained from EQUALITY of instance ids\n"
        "(never their magnitude)",
        "#ECEFF1", GREY, fs=9)
    note(ax, 50, 19, "immune to non-contiguous labels\n(min 2, max 5501 in this dataset)", fs=8.2)

    box(ax, 5, 4, 90, 9,
        "no uint8 anywhere in the label path",
        "#F5F5F5", GREY, fs=8.8)

    # ---------------- (c)
    ax = fig.add_subplot(gs[0, 2]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(c)  Why the $K_4$ reading is required", fontsize=10.5, pad=8)

    box(ax, 5, 76, 90, 14,
        "4-edge reading  (wrong)",
        "#FDECEA", BAD, fs=10, lw=1.8)
    note(ax, 50, 70, "3 of the 15 classes merge ONLY a diagonal pair\n"
                     "$\\Rightarrow$ indistinguishable from all-separate\n"
                     "$\\Rightarrow$ diagonal contact unconstrained", BAD, fs=8.4)

    box(ax, 5, 45, 90, 14,
        "$K_4$ reading  (correct)",
        "#E8F5E9", OURS, fs=10, lw=1.8)
    note(ax, 50, 39, "the same 3 classes become distinguishable\n"
                     "$\\Rightarrow$ all six pairs constrained\n"
                     "$\\Rightarrow$ zero extra parameters or FLOPs", OURS, fs=8.4)

    box(ax, 5, 9, 90, 16,
        "caveat reported in the paper\n"
        "those 3 classes occur 0 times in\n"
        "this dataset's ground truth",
        "#F5F5F5", GREY, fs=8.8)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_module_partition.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


# ================================================================ figure 2
def module_average() -> None:
    fig = plt.figure(figsize=(14.8, 7.0), dpi=200)
    gs = fig.add_gridspec(1, 3, wspace=0.13, left=0.02, right=0.985, top=0.86, bottom=0.05)

    # ---------------- (a)
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(a)  Two passes", fontsize=10.5, pad=8)

    box(ax, 6, 88, 88, 8, "features  $F$", "#E3F2FD", PRIOR, fs=9.5)
    arr(ax, (50, 87.5), (50, 83))
    box(ax, 6, 73, 88, 9, "pass 1:   $P^{(1)}(\\pi)$  over 15 classes",
        "#FFF8E1", WARN, fs=9.5)
    arr(ax, (50, 72.5), (50, 68))
    box(ax, 6, 52, 88, 15,
        "re-average within predicted groups\n"
        "$M_i = \\sum_{\\pi} P(\\pi)\\,\\mathrm{mean}_{j:\\,\\pi(j)=\\pi(i)} F_j$",
        "#E8F5E9", OURS, fs=8.8, lw=1.9)
    arr(ax, (50, 51.5), (50, 47))
    box(ax, 6, 37, 88, 9, "pass 2:   $P^{(2)}(\\pi)$     $\\leftarrow$ output",
        "#E8F5E9", OURS, fs=9.5, lw=1.8)
    note(ax, 50, 32, "pass 1 is not the answer; it is a\nreorganisation plan for the features",
         GREY, fs=8.4, style="italic")

    box(ax, 6, 12, 88, 15,
        "a pixel lies in up to 4 windows\n"
        "$\\Rightarrow$ up to 4 estimates of its group\n"
        "currently averaged with equal weight",
        "#ECEFF1", GREY, fs=8.6)
    note(ax, 50, 7, "confidence weighting is an alternative\nwe do not evaluate here", fs=8.2)

    # ---------------- (b)
    ax = fig.add_subplot(gs[0, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(b)  Why re-averaging can revise a wrong grouping",
                 fontsize=10.5, pad=8)

    note(ax, 50, 95, "truth: three separate instances;  pass 1 wrongly merges 1-2 and 2-3", fs=8.2)
    for i, (lab, col) in enumerate(zip("1 2 3".split(), ["#90CAF9", "#FFCC80", "#A5D6A7"])):
        box(ax, 6 + i * 31, 82, 26, 9, lab, col, "black", fs=12, lw=1.2)
    arr(ax, (50, 81.5), (50, 77))
    note(ax, 50, 74, "after re-averaging", fs=9, weight="bold")
    box(ax, 6, 61, 26, 10, "1=mean(1,2)", "#BBDEFB", GREY, fs=7.8, lw=1.1)
    box(ax, 37, 61, 26, 10, "2=mean(1,2,3)", "#FFE0B2", GREY, fs=7.8, lw=1.1)
    box(ax, 68, 61, 26, 10, "3=mean(2,3)", "#C8E6C9", GREY, fs=7.8, lw=1.1)

    box(ax, 6, 30, 88, 25,
        "cell 2 is pulled toward 1 and 3, while\n"
        "1 and 3 each absorb half of the SAME cell 2\n\n"
        "$\\Rightarrow$ 1 and 3 are declared different yet\n"
        "become more similar than they should be",
        "#FDECEA", BAD, fs=8.6, lw=1.7)
    note(ax, 50, 24, "the wrong link leaves a locally inconsistent\nrepresentation, which pass 2 can revise",
         BAD, fs=8.4)

    box(ax, 6, 6, 88, 14,
        "correct groupings survive:\nmembers are already similar, so averaging is denoising",
        "#E8F5E9", OURS, fs=8.6)

    # ---------------- (c)
    ax = fig.add_subplot(gs[0, 2]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.set_title("(c)  Overlapping-window consistency", fontsize=10.5, pad=8)

    cell = 10.0
    x0, y0 = 20, 80
    for r in range(3):
        for c in range(4):
            ax.add_patch(Rectangle((x0 + c * cell, y0 - r * cell), cell, cell,
                                   facecolor="#ECEFF1", edgecolor="white", linewidth=1.3))
    ax.add_patch(Rectangle((x0, y0 - cell), 2 * cell, 2 * cell, fill=False,
                           edgecolor=PRIOR, linewidth=2.4))
    ax.add_patch(Rectangle((x0 + cell, y0 - cell), 2 * cell, 2 * cell, fill=False,
                           edgecolor=WARN, linewidth=2.4, linestyle="--"))
    note(ax, 50, 92, "window A and window B share two cells", fs=8.6)
    note(ax, 50, 52, "a shared pair is seen by at most 2 windows\n(a diagonal pair by only 1)",
         GREY, fs=8.4)

    box(ax, 5, 34, 90, 15,
        "ground-truth disagreement over 870,444 checks\n"
        "100.000000%   (i.e. exactly zero)",
        "#E8F5E9", OURS, fs=8.8, lw=1.8)
    note(ax, 50, 29, "$\Rightarrow$ any model disagreement is pure error,\nwith no label noise",
         OURS, fs=8.4)

    box(ax, 5, 4, 90, 23,
        "used as a self-supervised term:\n"
        "penalise disagreement between\n"
        "overlapping windows on shared cells\n\n"
        "reach is bounded: redundancy is at most 2",
        "#F3E5F5", "#6A1B9A", fs=8.6)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_module_average.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    module_partition()
    module_average()
