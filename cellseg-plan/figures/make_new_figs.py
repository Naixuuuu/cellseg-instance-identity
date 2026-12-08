"""New publication figures for the cellseg paper.

Outputs into cellseg-plan/figures/ (the directory main.tex reads):
  fig_arch_clean.pdf/png   -- redrawn architecture, 192 mm (two-column full width)
  fig_res_delta.pdf/png    -- per-tile paired delta, 85 mm (single column)
  fig_res_seeds.pdf/png    -- per-run paired bars, 85 mm (single column)

Palette follows paper_figures (make_paper_figures.py):
  prior/blue #28649A | ours/green #26734D | standard/gray #626970
  error/red #AD4141  | ink #202830
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
})

BLUE, GREEN, GRAY, RED, INK = "#28649A", "#26734D", "#626970", "#AD4141", "#202830"
BLUE_F, GREEN_F, GRAY_F = "#EAF2F9", "#E9F2EC", "#F2F3F4"
MM = 1 / 25.4

FIG_DIR = Path(__file__).resolve().parent
DATA = FIG_DIR.parents[2] / "data"   # project/data


def canvas(w_mm: float, h_mm: float):
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, color=GRAY, fill=GRAY_F, fs=7.0, subfs=5.6,
        rounded=1.6, lw=0.8, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounded}",
                       facecolor=fill, edgecolor=color, linewidth=lw,
                       linestyle=(0, (3, 2)) if dashed else "solid", zorder=3)
    ax.add_patch(p)
    ty = y + h / 2 + (1.9 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold", zorder=5)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center",
                fontsize=subfs, color=color, zorder=5)


def arrow(ax, p0, p1, color=INK, lw=0.7, dashed=False, rad=0.0, ms=6):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                        color=color, linestyle=(0, (3, 2)) if dashed else "solid",
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1, zorder=4)
    ax.add_patch(a)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches=None, pad_inches=0.01)
    plt.close(fig)
    print("wrote", FIG_DIR / f"{name}.pdf")


# --------------------------------------------------------------------------- 1. architecture
def figure_arch():
    W, H = 192.0, 88.0
    fig, ax = canvas(W, H)

    # encoder / decoder columns
    box(ax, 63, 34, 30, 50, "Hiera encoder", "4 stages, 1/4 \u2192 1/32", BLUE, BLUE_F, fs=7.2)
    box(ax, 104, 40, 28, 44, "U-shaped decoder", "up1 \u2192 up2 \u2192 up3", BLUE, BLUE_F, fs=7.2)

    # level labels inside the columns (avoids collisions with the arrows)
    for y, lab in ((78, "1/4"), (66, "1/8"), (54, "1/16"), (42, "1/32")):
        ax.text(64.8, y, lab, ha="left", va="center", fontsize=5.2, color=BLUE)
    for y, lab in ((78, "up3 \u00b7 1/4"), (66, "up2 \u00b7 1/8"), (54, "up1 \u00b7 1/16")):
        ax.text(131.2, y, lab, ha="right", va="center", fontsize=5.2, color=BLUE)

    # input + adaptation
    box(ax, 3, 62, 22, 22, "Input", "H&E tile", GRAY, GRAY_F)
    box(ax, 31, 60, 26, 26, "Appearance-\nconditioned norm.", "\u03b3, \u03b2 from image stats", BLUE, BLUE_F, fs=6.4)
    arrow(ax, (25, 73), (31, 73))
    arrow(ax, (57, 73), (63, 73))

    # FiLM (prior) on decoder, drawn dashed per caption
    box(ax, 104, 24, 28, 13, "FiLM: stain \u2192 \u03b3, \u03b2", "prior", BLUE, BLUE_F, fs=5.8, dashed=True)
    arrow(ax, (118, 37), (118, 40), color=BLUE, dashed=True)

    # skips encoder -> decoder
    for y in (78, 66, 54):
        arrow(ax, (93, y), (104, y), color=BLUE, lw=0.5, dashed=True, ms=4)
    ax.text(98.5, 81.5, "skip", ha="center", va="bottom", fontsize=5.0, color=BLUE)

    # heads / module (right column)
    box(ax, 148, 72, 41, 12, "Semantic head  1\u00d71 \u2192 15", None, GRAY, GRAY_F, fs=6.4)
    box(ax, 148, 52, 41, 15, "Group-Feedback Block  (ours)",
        "15-class partition posterior at 1/4", GREEN, GREEN_F, fs=6.6, subfs=5.4)
    box(ax, 148, 32, 41, 13, "Boundary head  (ours)", "1\u00d71 \u2192 1 ch @ 1/4", GREEN, GREEN_F, fs=6.4)
    box(ax, 148, 12, 41, 13, "Watershed", "fixed parameters", GRAY, GRAY_F, fs=6.4)

    arrow(ax, (132.5, 78), (148, 78))                    # up3 -> semantic head
    arrow(ax, (132.5, 64), (148, 62), color=GREEN)       # up3 -> GFB (side branch)
    arrow(ax, (168.5, 72), (168.5, 67), color=GREEN, dashed=True, ms=5)   # feedback
    ax.text(169.8, 69.5, "feedback", ha="left", va="center", fontsize=5.0, color=GREEN)
    arrow(ax, (168.5, 52), (168.5, 45), color=GREEN)     # GFB -> boundary
    arrow(ax, (168.5, 32), (168.5, 25))                  # boundary -> watershed

    # evaluation
    box(ax, 3, 8, 92, 20, "Identity-preserving evaluation  (ours)",
        "8-bit label buffer \u2192 instances, preserved label values, no connectivity repair",
        GREEN, GREEN_F, fs=6.8, subfs=5.4)
    arrow(ax, (148, 18.5), (95, 18.5), color=INK, lw=0.7)

    # legend
    lx, ly = 108, 8
    for i, (c, f, t) in enumerate(((BLUE, BLUE_F, "prior / reference configuration"),
                                   (GREEN, GREEN_F, "this work"),
                                   (GRAY, GRAY_F, "standard practice"))):
        x = lx + i * 28
        ax.add_patch(FancyBboxPatch((x, ly), 3.4, 2.6, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=f, edgecolor=c, linewidth=0.7))
        ax.text(x + 4.6, ly + 1.3, t, ha="left", va="center", fontsize=5.0, color=INK)

    save(fig, "fig_arch_clean")


# --------------------------------------------------------------------------- data
def load_per_image(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["tile_id"]] = float(r["pq_corrected"])
    return rows


def paired(split: str):
    a = load_per_image(DATA / "round-01/per_image" / f"A2FT_s{split}.csv")
    b = load_per_image(DATA / "round-01/per_image" / f"B0FT_s{split}.csv")
    keys = sorted(set(a) & set(b))
    return [a[k] - b[k] for k in keys], [a[k] for k in keys], [b[k] for k in keys]


def bootstrap_ci(xs, n=4000, seed=0):
    import random
    rnd = random.Random(seed)
    m = len(xs)
    means = []
    for _ in range(n):
        means.append(sum(rnd.choice(xs) for _ in range(m)) / m)
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def figure_delta():
    d37, _, _ = paired("1037")
    d38, _, _ = paired("1038")
    d = d37 + d38
    mean = sum(d) / len(d)
    lo, hi = bootstrap_ci(d)

    fig, ax = plt.subplots(figsize=(85 * MM, 62 * MM))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.97, bottom=0.19)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.hist(d, bins=36, color=BLUE_F, edgecolor=BLUE, linewidth=0.45, zorder=2)
    top = ax.get_ylim()[1]
    ax.axvspan(lo, hi, ymax=0.22, color=GREEN, alpha=0.25, lw=0, zorder=1)
    ax.axvline(0, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax.axvline(mean, color=GREEN, lw=1.1, zorder=4)
    ax.set_ylim(0, top)
    ax.annotate(f"mean {mean:+.4f}\n95% CI [{lo:+.4f}, {hi:+.4f}]",
                xy=(mean, top * 0.80), xytext=(mean + 0.045, top * 0.88),
                fontsize=5.3, color=GREEN, va="center",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.5))
    ax.set_xlabel("per-tile $\\Delta$ corrected PQ  (A2FT $-$ B0FT)", fontsize=6.0)
    ax.set_ylabel("number of tiles", fontsize=6.0)
    ax.tick_params(labelsize=5.2, width=0.5, length=2)
    ax.text(0.02, 0.96, f"n = {len(d)} tiles",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.0, color=GRAY)
    save(fig, "fig_res_delta")


def figure_seeds():
    fig, ax = plt.subplots(figsize=(85 * MM, 56 * MM))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.96, bottom=0.16)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    splits = ("1037", "1038")
    vals = []
    for i, sp in enumerate(splits):
        _, a, b = paired(sp)
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        vals += [ma, mb]
        ax.plot([i - 0.16, i + 0.16], [mb, ma], color=INK, lw=0.6, zorder=2)
        ax.scatter([i - 0.16], [mb], s=22, color=GRAY, zorder=3, label="B0FT" if i == 0 else None)
        ax.scatter([i + 0.16], [ma], s=22, color=GREEN, zorder=3, label="A2FT (ours)" if i == 0 else None)
        ax.text(i, max(ma, mb) + 0.0016, f"{ma - mb:+.4f}", ha="center", va="bottom",
                fontsize=5.4, color=GREEN)

    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.35
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks([0, 1], [f"seed {s}" for s in splits])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("test corrected PQ (tile mean)", fontsize=6.0)
    ax.tick_params(labelsize=5.4, width=0.5, length=2)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", handletextpad=0.3, borderpad=0.1)
    save(fig, "fig_res_seeds")


# --------------------------------------------------------------------------- external + scatter
def load_csv(path):
    out = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["tile_id"]] = float(r["pq_corrected"])
    return out


def figure_external():
    a = load_csv(DATA / "round-01/pannuke/pn_A2FT_s1037_per_image.csv")
    b = load_csv(DATA / "round-01/pannuke/pn_B0FT_s1037_per_image.csv")
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    mean = sum(d) / len(d)
    pos = sum(1 for x in d if x > 0)
    lo, hi = bootstrap_ci(d, n=2000, seed=1)

    fig, ax = plt.subplots(figsize=(85 * MM, 56 * MM))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.97, bottom=0.20)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.hist(d, bins=60, color=GREEN_F, edgecolor=GREEN, linewidth=0.4, zorder=2)
    top = ax.get_ylim()[1]
    ax.axvline(0, color=GRAY, lw=0.7, ls=(0, (3, 2)))
    ax.axvline(mean, color=GREEN, lw=1.1)
    ax.set_ylim(0, top * 1.18)
    ax.text(0.98, 0.93, f"mean {mean:+.4f}\n{100*pos/len(d):.1f}% of tiles improve\nn = {len(d)} PanNuke tiles",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=GREEN)
    ax.set_xlabel("per-tile $\\Delta$ corrected PQ on PanNuke", fontsize=5.8)
    ax.set_ylabel("number of tiles", fontsize=5.8)
    ax.tick_params(labelsize=5.0, width=0.5, length=2)
    save(fig, "fig_external_pannuke")


def figure_scatter():
    a = load_csv(DATA / "round-01/per_image/A2FT_s1037.csv")
    b = load_csv(DATA / "round-01/per_image/B0FT_s1037.csv")
    keys = sorted(set(a) & set(b))
    xs = [b[k] for k in keys]
    ys = [a[k] for k in keys]
    above = sum(1 for x, y in zip(xs, ys) if y > x)

    fig, ax = plt.subplots(figsize=(85 * MM, 70 * MM))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.16)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hi = max(max(xs), max(ys)) * 1.02
    ax.plot([0, hi], [0, hi], color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(xs, ys, s=5, color=GREEN, alpha=0.65, linewidth=0, zorder=2)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("baseline (B0FT) corrected PQ per tile", fontsize=5.8)
    ax.set_ylabel("ours (A2FT) corrected PQ", fontsize=5.8)
    ax.tick_params(labelsize=5.0, width=0.5, length=2)
    ax.text(0.04, 0.96, f"{100*above/len(xs):.1f}% above the diagonal\nn = {len(xs)} test tiles (seed 1037)",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color=GREEN)
    save(fig, "fig_res_scatter")


if __name__ == "__main__":
    figure_arch()
    try:
        figure_delta()
        figure_seeds()
        figure_external()
        figure_scatter()
    except FileNotFoundError as exc:
        print("data figures skipped:", exc)
