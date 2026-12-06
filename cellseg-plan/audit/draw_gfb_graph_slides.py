"""Two figures explaining the GRAPH PROPERTIES that the GFB mechanism exploits.

  Figure 3: Equivalence relation vs general graph -- why "graph -> connected
            components" performs a closure that amplifies every local error.
  Figure 4: Percolation on a sparse graph -- why the damage is NON-LINEAR in the
            false-positive rate, using the measured numbers.

Rendered to PNG + PDF + SVG, CJK-safe.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

C_OK = "#2E7D32"
C_BAD = "#C62828"
C_ACC = "#1565C0"
C_GREY = "#616161"
C_WARN = "#EF6C00"


def node(ax, x, y, label, color, r=0.34, fs=12):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="black", linewidth=1.3, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=4)


def edge(ax, p1, p2, color="black", lw=2.0, ls="-", z=2):
    kw = {}
    if isinstance(ls, tuple):
        # matplotlib drops dash tuples passed through `linestyle` for Line2D;
        # apply them as explicit dash on/off so the dotted edge actually renders.
        kw["dashes"] = ls[1]
        ls = "-"
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=lw,
            linestyle=ls, zorder=z, solid_capstyle="round", **kw)


def arr(ax, p1, p2, color="black", lw=2.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=lw, color=color, linestyle=ls))


# ==========================================================================
# FIGURE 3 -- equivalence relation vs general graph
# ==========================================================================
def figure3() -> None:
    fig = plt.figure(figsize=(15.0, 6.6), dpi=190)
    gs = fig.add_gridspec(1, 3, wspace=0.10, left=0.02, right=0.985,
                          top=0.855, bottom=0.075)

    # ---------- panel A: an ordinary graph with a contradiction
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(A) 逐对判断 → 一张「一般图」\n它可以有矛盾", fontsize=13, pad=10)

    node(ax, 2.0, 6.4, "A", "#90CAF9")
    node(ax, 5.0, 6.4, "B", "#FFCC80")
    node(ax, 8.0, 6.4, "C", "#A5D6A7")
    edge(ax, (2.0, 6.4), (5.0, 6.4), C_OK, 3.2)
    edge(ax, (5.0, 6.4), (8.0, 6.4), C_OK, 3.2)
    ax.text(3.5, 6.95, "判:同一", ha="center", fontsize=10.5, color=C_OK)
    ax.text(6.5, 6.95, "判:同一", ha="center", fontsize=10.5, color=C_OK)

    ax.text(5.0, 5.35, "图上 A 和 C 之间「没有边」", ha="center", fontsize=11)
    ax.text(5.0, 4.72, "= 模型判「不同实例」", ha="center",
            fontsize=11.5, color=C_BAD, weight="bold")
    ax.text(5.0, 4.05, "(画得出来,但和上面两句矛盾)", ha="center",
            fontsize=10.3, color=C_GREY, style="italic")

    ax.add_patch(FancyBboxPatch((0.6, 1.05), 8.8, 2.5,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.6, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 2.95, "取连通分量 = 做一次「闭包」", ha="center",
            fontsize=12, weight="bold", color=C_BAD)
    ax.text(5.0, 2.25, "A ── B ── C   →   三者被并成一个分量", ha="center", fontsize=11)
    ax.text(5.0, 1.55, "每一笔局部错误,都在这一步被扩散到整个分量",
            ha="center", fontsize=11, color=C_BAD)

    # ---------- panel B: partition = closure built in
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(B) 输出「划分」\n闭包已经写在输出空间里", fontsize=13, pad=10)

    node(ax, 2.0, 6.4, "A", "#90CAF9")
    node(ax, 5.0, 6.4, "B", "#FFCC80")
    node(ax, 8.0, 6.4, "C", "#A5D6A7")
    # solid = edges the model draws itself
    edge(ax, (2.0, 6.4), (5.0, 6.4), C_OK, 3.2)
    edge(ax, (5.0, 6.4), (8.0, 6.4), C_OK, 3.2)
    # dashed = the edge implied by transitivity, which the partition supplies
    # for free (drawn on a slightly raised arc so it is actually visible)
    ax.plot([2.0, 5.0, 8.0], [6.4, 6.85, 6.4], color=C_OK, linewidth=2.6,
            linestyle="--", dashes=(4, 2), zorder=5)
    ax.text(5.0, 7.35, "A=B 且 B=C", ha="center", fontsize=10.8, color=C_OK)
    ax.text(5.0, 5.45, "划分里 A=B=C 自动成立", ha="center", fontsize=11.5,
            color=C_OK, weight="bold")
    ax.text(5.0, 4.78, "(虚线边不是模型画的,是划分蕴含的)", ha="center",
            fontsize=10.2, color=C_GREY, style="italic")

    ax.add_patch(FancyBboxPatch((0.6, 1.05), 8.8, 2.5,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.6, edgecolor=C_OK, facecolor="#E8F5E9"))
    ax.text(5.0, 2.95, "15 种划分,每一种都已是闭包", ha="center",
            fontsize=12, weight="bold", color=C_OK)
    ax.text(5.0, 2.25, "所以不存在「图对了、闭包错了」这个中间环节",
            ha="center", fontsize=11)
    ax.text(5.0, 1.55, "矛盾不是被惩罚掉的,是表示不出来", ha="center",
            fontsize=11, color=C_OK)

    # ---------- panel C: the takeaway
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(C) 一句话", fontsize=13, pad=10)

    ax.add_patch(FancyBboxPatch((0.5, 5.7), 9.0, 3.5,
                                boxstyle="round,pad=0.10,rounding_size=0.10",
                                linewidth=2.0, edgecolor=C_ACC, facecolor="#E8F0FE"))
    ax.text(5.0, 8.42, "机制利用的图特性", ha="center", fontsize=12.5,
            weight="bold", color=C_ACC)
    ax.text(5.0, 7.55, "「同一实例」是等价关系", ha="center", fontsize=12)
    ax.text(5.0, 6.95, "→ 必然闭包", ha="center", fontsize=12, color=C_ACC)
    ax.text(5.0, 6.22, "而「逐对判断」只是一般图,可以不闭包",
            ha="center", fontsize=11)

    ax.add_patch(FancyBboxPatch((0.5, 1.35), 9.0, 3.85,
                                boxstyle="round,pad=0.10,rounding_size=0.10",
                                linewidth=1.7, edgecolor=C_WARN, facecolor="#FFF3E0"))
    ax.text(5.0, 4.62, "为什么这很重要", ha="center", fontsize=12, weight="bold", color=C_WARN)
    ax.text(5.0, 3.90, "「图 → 连通分量」本身", ha="center", fontsize=11)
    ax.text(5.0, 3.42, "就是一次闭包运算", ha="center", fontsize=11.5,
            weight="bold", color=C_WARN)
    ax.text(5.0, 2.72, "每一笔局部错误", ha="center", fontsize=11)
    ax.text(5.0, 2.24, "都在这一步被放大到整个分量", ha="center", fontsize=11)
    ax.text(5.0, 1.62, "→ 实测最坏:5,130 个实例塌成一个", ha="center",
            fontsize=11, color=C_BAD, weight="bold")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "gfb_slide3_graph_property.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


# ==========================================================================
# FIGURE 4 -- percolation, non-linear damage
# ==========================================================================
def figure4() -> None:
    fig = plt.figure(figsize=(15.0, 6.2), dpi=190)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.15,
                          left=0.055, right=0.985, top=0.86, bottom=0.115)

    # measured values from audit/falsify_designA_v3_cmp.json (radius=2)
    rates = [0.01, 0.05, 0.10, 0.20]
    mean_lost = [1.52, 4.41, 8.18, 14.10]
    worst_lost = [393, 1938, 3615, 5130]

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(rates))
    w = 0.37
    b1 = ax.bar(x - w / 2, mean_lost, w, label="平均损失(整库)", color="#90CAF9", edgecolor="black", linewidth=1.0)
    b2 = ax.bar(x + w / 2, worst_lost, w, label="最坏一张图损失", color="#EF9A9A", edgecolor="black", linewidth=1.0)
    ax.bar_label(b1, fmt="%.1f", fontsize=10, padding=2)
    ax.bar_label(b2, fontsize=10, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["1%", "5%", "10%", "20%"], fontsize=12)
    ax.set_xlabel("假阳性连接的比例(模型把「不同实例」误判为「同一实例」)", fontsize=12)
    ax.set_ylabel("损失的实例数", fontsize=12)
    ax.set_title("损失不是线性增长 —— 是相变", fontsize=13.5, pad=10)
    ax.legend(fontsize=10.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_ylim(0, 5900)

    # annotate the sharp jump
    ax.annotate("", xy=(3.18, 5130), xytext=(0.82, 393),
                arrowprops=dict(arrowstyle="-|>", color=C_BAD, lw=2.0,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(2.05, 2600, "假阳性 1% → 20%(×20)\n最坏损失 ×13", fontsize=11,
            color=C_BAD, ha="center", weight="bold")

    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("为什么是非线性的", fontsize=13.5, pad=10)

    ax.add_patch(FancyBboxPatch((0.5, 6.45), 9.0, 3.0,
                                boxstyle="round,pad=0.09,rounding_size=0.09",
                                linewidth=1.8, edgecolor=C_ACC, facecolor="#E8F0FE"))
    ax.text(5.0, 8.85, "稀疏图的渗流", ha="center", fontsize=12.5,
            weight="bold", color=C_ACC)
    ax.text(5.0, 8.05, "边密度一旦越过阈值", ha="center", fontsize=11.5)
    ax.text(5.0, 7.42, "「巨分量」会突然出现", ha="center", fontsize=12,
            weight="bold", color=C_ACC)
    ax.text(5.0, 6.78, "→ 少量假边就能把整片连成一坨", ha="center", fontsize=11)

    ax.add_patch(FancyBboxPatch((0.5, 3.35), 9.0, 2.75,
                                boxstyle="round,pad=0.09,rounding_size=0.09",
                                linewidth=1.8, edgecolor=C_WARN, facecolor="#FFF3E0"))
    ax.text(5.0, 5.55, "为什么密集图最脆弱", ha="center", fontsize=12.5,
            weight="bold", color=C_WARN)
    ax.text(5.0, 4.80, "mIF 前景占比中位 92.5%", ha="center", fontsize=11.5)
    ax.text(5.0, 4.18, "→ 本来就接近渗流临界点", ha="center", fontsize=11.5)
    ax.text(5.0, 3.66, "→ 加一点噪声就崩", ha="center", fontsize=11.5,
            color=C_WARN, weight="bold")

    ax.add_patch(FancyBboxPatch((0.5, 0.55), 9.0, 2.35,
                                boxstyle="round,pad=0.09,rounding_size=0.09",
                                linewidth=1.6, edgecolor=C_OK, facecolor="#E8F5E9"))
    ax.text(5.0, 2.42, "所以「清割」比「改分类」更值钱", ha="center",
            fontsize=12, weight="bold", color=C_OK)
    ax.text(5.0, 1.72, "零参数 motif 剪枝:最坏 5,130 → 1,466", ha="center", fontsize=11.5)
    ax.text(5.0, 1.08, "GFB 要赢,必须赢过这条线", ha="center", fontsize=11.5,
            color=C_BAD, weight="bold")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "gfb_slide4_percolation.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    figure3()
    figure4()
