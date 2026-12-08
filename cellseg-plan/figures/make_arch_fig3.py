"""Architecture figure v3.

Main panel: the adopted method, wired exactly as train/wrap_model.py builds it
(Hiera-L 4-stage pyramid -> 3-level U-Net decoder -> F @1/4 -> three heads).
Bottom band: the rejected detail-injection branch (Haar HDDB) plus the panel
showing why it was rejected (Round-02, val n=201, s1031, ep40, single seed).

Numbers in the inset are taken verbatim from docs/02-轮次记录/round-02/结果.md.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
})
GRAY, GRAY_F = "#4E555C", "#EFF1F3"
BLUE, BLUE_F = "#28649A", "#E6EDF4"
GREEN, GREEN_F = "#26734D", "#E4F0E8"
RED = "#AD4141"
INK = "#1A2026"

W, H = 192.0, 132.0
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, label, sub="", edge=GRAY, face=GRAY_F, lw=0.9, fs=6.3, sfs=5.2,
        ls="-", weight="bold", r=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=edge, facecolor=face,
                                linestyle=ls, zorder=3))
    cy = y + h / 2 if not sub else y + h * 0.62
    ax.text(x + w / 2, cy, label, ha="center", va="center", fontsize=fs,
            color=edge, weight=weight, zorder=4)
    if sub:
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                fontsize=sfs, color=INK, zorder=4)


def arrow(p, q, color=INK, lw=0.9, style="-|>", ls="-", rad=0.0, ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2,
                                 shrinkA=0, shrinkB=0))


# =============================================================== main panel =====
ax.text(1.5, 96.6, "Hiera-L encoder · 4-stage pyramid", ha="left", va="center",
        fontsize=6.3, color=GRAY, weight="bold")
ax.text(29.8, 96.6, "U-Net decoder", ha="left", va="center", fontsize=6.3,
        color=GRAY, weight="bold")

box(1.5, 85.0, 12.0, 8.5, "H&E window", "256 × 256 px", fs=6.2, sfs=5.0)
box(1.5, 70.0, 12.0, 8.5, "image stats", r"stain → $\gamma,\beta$",
    edge=BLUE, face=BLUE_F, ls="--", fs=6.0, sfs=5.0)

ENC = [("1/4", 78.0, 16.0), ("1/8", 66.0, 14.0), ("1/16", 54.0, 12.0), ("1/32", 42.0, 10.0)]
enc = []
for name, y, w in ENC:
    x = 19.0 - w / 2
    box(x, y, w, 8.0, name, "256 ch", fs=6.4, sfs=5.0)
    enc.append((x, y, w, 8.0))
    ax.text(x + w - 1.1, y + 1.6, "RFB", fontsize=4.5, color=GRAY,
            style="italic", va="center", ha="right")
for i in range(3):
    arrow((19.0, enc[i][1]), (19.0, enc[i + 1][1] + 8.0), color=GRAY, lw=0.8, ms=5)
arrow((13.5, 89.2), (enc[0][0] + 3.0, 86.0), color=GRAY)
arrow((13.5, 74.2), (enc[0][0] + 1.0, 80.0), color=BLUE, ls=(0, (2.5, 1.4)), lw=0.8, ms=5)

DEC = [("up1", "1/16", 54.0, 12.0), ("up2", "1/8", 66.0, 14.0), ("up3", "1/4", 78.0, 16.0)]
dec = []
for name, res, y, w in DEC:
    x = 37.6 - w / 2
    box(x, y, w, 8.0, f"{name} · {res}", "", fs=6.0)
    dec.append((x, y, w, 8.0))
for i in range(2):
    arrow((37.6, dec[i][1] + 8.0), (37.6, dec[i + 1][1]), color=GRAY, lw=0.8, ms=5)
for i in range(3):                      # enc 1/4,1/8,1/16 -> dec up3,up2,up1
    ex, ey, ew, eh = enc[i]
    dx = dec[2 - i][0]
    arrow((ex + ew + 0.4, ey + 4.0), (dx - 0.3, ey + 4.0),
          color=BLUE, lw=0.8, ls=(0, (3, 1.5)), ms=5)
ax.text(28.2, 91.2, "skip connections", fontsize=4.9, color=BLUE, style="italic",
        ha="center")

box(46.5, 78.0, 8.0, 8.0, "$F$", "64 ch @ 1/4", edge=GREEN, face=GREEN_F, fs=6.6, sfs=4.9)
arrow((44.2, 82.0), (46.5, 82.0), color=GREEN, lw=1.0)

# auxiliary deep-supervision heads below the decoder
box(30.5, 30.0, 8.0, 7.0, "side1", "aux 1/16", fs=5.6, sfs=4.6)
box(40.0, 30.0, 8.0, 7.0, "side2", "aux 1/8", fs=5.6, sfs=4.6)
arrow((34.5, 54.0), (34.5, 37.0), color=GRAY, lw=0.7, ls=(0, (2, 1.2)), ms=4.5)
arrow((44.0, 54.0), (44.0, 37.0), color=GRAY, lw=0.7, ls=(0, (2, 1.2)), ms=4.5)
ax.text(39.2, 27.0, "training-time auxiliary supervision", fontsize=4.8,
        color=GRAY, style="italic", ha="center")

# heads
box(56.0, 84.0, 20.5, 8.0, "Semantic head 1×1", "15 per-pixel classes", fs=6.1, sfs=5.0)
box(80.0, 84.0, 18.0, 8.0, "×4 upsample", "to full resolution", fs=6.0, sfs=5.0)
arrow((76.5, 88.0), (80.0, 88.0), color=GRAY)

box(56.0, 68.0, 20.5, 9.0, "Partition head", "15 classes @ 1/4", edge=GREEN,
    face=GREEN_F, fs=6.1, sfs=5.0)
box(80.0, 68.0, 18.0, 9.0, "6 pair logits", "adjacent-cell pairs", edge=GREEN,
    face=GREEN_F, fs=6.0, sfs=5.0)
arrow((76.5, 72.5), (80.0, 72.5), color=GREEN)

box(56.0, 50.0, 20.5, 9.0, "Boundary head 1×1", "1 ch @ 1/4", edge=GREEN,
    face=GREEN_F, fs=6.1, sfs=5.0)

arrow((54.5, 83.0), (60.0, 84.0), color=GREEN, lw=0.9)
arrow((54.5, 80.0), (60.0, 76.0), color=GREEN, lw=0.9)
arrow((54.5, 77.0), (60.0, 58.0), color=GREEN, lw=0.9)

# decoding + evaluation
box(80.0, 46.0, 18.0, 8.5, "merge pairs", r"threshold $\tau$ from val",
    edge=GREEN, face=GREEN_F, fs=5.9, sfs=4.9)
box(56.0, 34.0, 20.5, 8.5, "watershed", r"fixed $\sigma$, $k$", fs=5.9, sfs=4.9)
box(80.0, 30.0, 18.0, 12.0, "identity-preserving", "evaluation · 8-bit buffer",
    edge=GREEN, face=GREEN_F, fs=5.6, sfs=4.7)
arrow((89.0, 68.0), (89.0, 54.5), color=GREEN)
arrow((66.2, 50.0), (66.2, 42.5), color=GREEN)
arrow((80.0, 50.2), (74.0, 42.5), color=GREEN, rad=0.12)
arrow((76.5, 38.2), (80.0, 38.2), color=GREEN, lw=1.0)

# separators and legend
ax.plot([1.5, 98.5], [25.0, 25.0], color="#B9BFC6", lw=0.7, ls=(0, (5, 3)))
ax.add_patch(Rectangle((1.5, 22.6), 3.2, 1.5, facecolor=GRAY_F, edgecolor=GRAY, lw=0.7))
ax.text(5.4, 23.35, "upstream SAM2-UNet", fontsize=4.9, va="center", color=GRAY)
ax.add_patch(Rectangle((24.0, 22.6), 3.2, 1.5, facecolor=GREEN_F, edgecolor=GREEN, lw=0.7))
ax.text(27.9, 23.35, "this work", fontsize=4.9, va="center", color=GREEN)
ax.add_patch(Rectangle((38.0, 22.6), 3.2, 1.5, facecolor=BLUE_F, edgecolor=BLUE, lw=0.7, ls="--"))
ax.text(41.9, 23.35, "skip / conditioning", fontsize=4.9, va="center", color=BLUE)
ax.text(60.0, 23.35,
        r"$\mathcal{L}=\mathcal{L}_{\mathrm{sem}}+\lambda_b\mathcal{L}_{\mathrm{bnd}}+\lambda_p\mathcal{L}_{\mathrm{part}}$",
        fontsize=6.0, va="center", color=INK)

# ================================================== rejected detail-injection ==
ax.text(1.5, 19.6, "rejected branch: Haar detail pyramid (HDDB)", fontsize=5.5,
        color=RED, weight="bold", ha="left")
ax.text(1.5, 17.4, r"$+8.8$ k parameters, zero-init $\gamma$ gate on $F$",
        fontsize=4.7, color=RED, style="italic", ha="left")

box(1.5, 8.0, 9.0, 7.5, "Haar WT", "LL, H, V, D", edge=GRAY, ls="--", fs=5.4, sfs=4.4)
SUBS = [("LL$_2$", "1/4", 11.5), ("$T_4$", "1/8", 20.0), ("$T_8$", "1/16", 28.5)]
for name, res, x in SUBS:
    box(x, 8.0, 7.6, 7.5, name, res, edge=GRAY, ls="--", fs=5.6, sfs=4.4)
    arrow((10.6, 11.7), (x, 11.7), color=GRAY, lw=0.6, ls=(0, (2, 1.2)), ms=4)
ax.plot([38.7, 47.4, 47.4], [10.4, 10.4, 77.4], color=RED, lw=0.75,
        ls=(0, (2.6, 1.6)), zorder=2)
ax.plot([45.9, 48.9], [44.0, 47.0], color=RED, lw=1.5, zorder=5)
ax.plot([45.9, 48.9], [47.0, 44.0], color=RED, lw=1.5, zorder=5)
ax.text(49.8, 45.5, "not adopted", fontsize=4.7, color=RED, style="italic", va="center", ha="left")

# ------------------------------------------------------------- inset (effect) --
iax = fig.add_axes([0.575, 0.030, 0.195, 0.115])
iax.set_facecolor("none")
base, haar, gate = 0.5834, 0.5854, 0.005
bars = [("base", base, GRAY), ("+HDDB", haar, BLUE)]
for i, (name, v, c) in enumerate(bars):
    iax.barh(i, v - 0.575, left=0.575, height=0.52, color=c, edgecolor="none", alpha=0.9)
    iax.text(v + 0.0007, i, f"{v:.4f}", va="center", ha="left", fontsize=5.2, color=c,
             weight="bold")
iax.axvline(base + gate, color=RED, lw=0.9, ls=(0, (3, 2)))
iax.text(base + gate, 1.55, "gate +0.005", fontsize=4.7, color=RED,
         va="center", ha="center")
iax.set_yticks([0, 1]); iax.set_yticklabels(["base", "+HDDB"], fontsize=5.2)
iax.set_xlim(0.575, 0.5925); iax.set_ylim(-0.62, 1.75)
iax.set_xticks([0.576, 0.580, 0.584, 0.588])
iax.tick_params(axis="x", labelsize=4.6, length=1.6, pad=1.0)
iax.tick_params(axis="y", length=0, pad=1.4)
for s in ("top", "right"):
    iax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    iax.spines[s].set_linewidth(0.6); iax.spines[s].set_color("#8C939B")
iax.set_xlabel("")
fig.text(0.575, 0.168, "effect on corrected PQ (val 201, seed s1031)",
         fontsize=5.0, color=RED, weight="bold", ha="left")
fig.text(0.575, 0.1525,
         r"$\Delta=+0.0020<+0.005$ · merge $-1.19$ · split $-1.63$ · SQ $-0.0041$",
         fontsize=4.8, color=INK, ha="left")

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_arch_v3.{ext}", dpi=600 if ext == "png" else None)
plt.close(fig)
print("wrote", HERE / "fig_arch_v3.pdf")
