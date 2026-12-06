"""Two presentation figures for the GFB mechanism.

  Figure 1: WHY the output space matters -- equivalence relation vs independent
            per-pair decisions, the 15 partition classes, and the K4 correction.
  Figure 2: HOW it is used -- group averaging, why errors get amplified and
            become visible, and the two-pass loop.

Rendered to PNG (for slides) + PDF/SVG (for print/vector).
CJK font: Microsoft YaHei (DejaVu has no CJK glyphs).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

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


def box(ax, x, y, w, h, text, fc, ec="black", fs=11, lw=1.3, alpha=1.0, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arr(ax, p1, p2, color="black", lw=2.0, ls="-", style="-|>"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=15,
                                 linewidth=lw, color=color, linestyle=ls))


# ==========================================================================
# FIGURE 1 -- the principle
# ==========================================================================
def figure1() -> None:
    fig = plt.figure(figsize=(15.0, 7.6), dpi=190)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.12,
                          left=0.02, right=0.985, top=0.885, bottom=0.045)

    # ---------------- left: the equivalence-relation problem
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("问题:实例身份是等价关系\n而“逐对判断”的输出空间里含矛盾", fontsize=14, pad=12)

    box(ax, 0.5, 8.15, 9.0, 1.45,
        "「属于同一个实例」必须满足三条:\n自反 · 对称 · 传递",
        "#E8F0FE", ec=C_ACC, fs=12.5, lw=1.8)

    ax.text(5.0, 7.55, "逐对独立判断 = 分别决定每一条边", ha="center",
            fontsize=12, weight="bold", color=C_GREY)

    ax.add_patch(FancyBboxPatch((0.5, 4.05), 9.0, 3.15,
                                boxstyle="round,pad=0.06,rounding_size=0.08",
                                linewidth=1.6, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 6.72, "独立边头可以同时输出这三句:", ha="center", fontsize=11.5)
    ax.text(5.0, 6.02, "A = B", ha="center", fontsize=14, color=C_OK, weight="bold")
    ax.text(5.0, 5.42, "B = C", ha="center", fontsize=14, color=C_OK, weight="bold")
    ax.text(5.0, 4.82, "A ≠ C", ha="center", fontsize=14, color=C_BAD, weight="bold")
    ax.text(5.0, 4.28, "↑ 前两句蕴含 A = C,所以第三句是矛盾", ha="center",
            fontsize=11, color=C_BAD)

    box(ax, 0.5, 1.55, 9.0, 2.05,
        "后果:矛盾沿连通性传递 → 级联合并\n"
        "实测最坏一张图:5,130 个实例塌成一个",
        "#FFF3E0", ec=C_WARN, fs=12.5, lw=1.8)

    ax.text(5.0, 0.75, "根本原因:矛盾不是“学得不好”,\n而是输出空间里本来就有它",
            ha="center", fontsize=11.5, style="italic", color=C_GREY)

    # ---------------- right: the 15 classes + K4
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("解法:不判断“每对”,而是判断“这 4 个像素怎么分组”\n"
                 "4 个像素的划分方式只有 15 种 —— 里面没有矛盾",
                 fontsize=14, pad=12)

    # the 15 partitions, drawn as 2x2 mini-grids
    parts = [
        ((0, 0, 0, 0),), ((0, 0, 0, 1),), ((0, 0, 1, 0),), ((0, 0, 1, 1),),
        ((0, 0, 1, 2),), ((0, 1, 0, 0),), ((0, 1, 0, 1),), ((0, 1, 0, 2),),
        ((0, 1, 1, 0),), ((0, 1, 1, 1),), ((0, 1, 1, 2),), ((0, 1, 2, 0),),
        ((0, 1, 2, 1),), ((0, 1, 2, 2),), ((0, 1, 2, 3),),
    ]
    pal = ["#90CAF9", "#A5D6A7", "#FFCC80", "#CE93D8", "#EF9A9A"]
    x0, y0, dx, dy, s = 1.35, 7.05, 1.62, 1.62, 0.52
    for idx, (p,) in enumerate(parts):
        r, c = divmod(idx, 5)
        bx = x0 + c * dx
        by = y0 - r * dy
        for k, lab in enumerate(p):
            rr, cc = divmod(k, 2)
            ax.add_patch(Rectangle((bx + cc * s, by - rr * s), s, s,
                                   facecolor=pal[lab % len(pal)],
                                   edgecolor="white", linewidth=1.6))
        ax.text(bx + s - 0.06, by + 0.10, str(idx), fontsize=7.5, color="#333333")

    ax.text(5.0, 8.62, "15 种划分(数字 = 类别下标)", ha="center", fontsize=11.5, weight="bold")
    ax.text(5.0, 2.72, "颜色相同 = 判为同一个实例", ha="center", fontsize=10.5, color=C_GREY)

    # K4 correction panel
    ax.add_patch(FancyBboxPatch((0.45, 0.45), 9.1, 2.05,
                                boxstyle="round,pad=0.06,rounding_size=0.08",
                                linewidth=1.8, edgecolor=C_OK, facecolor="#E8F5E9"))
    ax.text(5.0, 2.08, "关键修正:窗口必须按完全图 K4 读(对角线也算相邻)",
            ha="center", fontsize=11.8, weight="bold", color=C_OK)
    ax.text(5.0, 1.42, "只算 4 条边时,15 类里有 3 类「只合并对角」"
                       "与「全部分开」不可区分", ha="center", fontsize=10.5)
    ax.text(5.0, 0.87, "→ 对角相接的两个实例得不到任何约束"
                       "(而实测最大的失败恰恰是对角的:232 张图 / 6,448 个实例)",
            ha="center", fontsize=10.5, color=C_BAD)
    ax.text(5.0, 0.40, "改成 6 对全约束:划分仍是 15 种,代价为零",
            ha="center", fontsize=10.5, style="italic", color=C_GREY)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "gfb_slide1_principle.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


# ==========================================================================
# FIGURE 2 -- the mechanism
# ==========================================================================
def figure2() -> None:
    fig = plt.figure(figsize=(15.0, 6.4), dpi=190)
    gs = fig.add_gridspec(1, 3, wspace=0.14, left=0.025, right=0.985,
                          top=0.855, bottom=0.10)

    # ---------------- panel 1: two passes
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("① 两遍:第一遍只是“假设”", fontsize=13.5, pad=10)

    box(ax, 0.6, 8.0, 8.8, 1.3, "原始特征  F", "#E3F2FD", ec=C_ACC, fs=12.5)
    arr(ax, (5.0, 7.95), (5.0, 7.05))
    box(ax, 0.6, 5.7, 8.8, 1.3, "第 1 遍预测:每个窗口 15 类概率  P(1)",
        "#FFF8E1", ec=C_WARN, fs=11.5)
    arr(ax, (5.0, 5.65), (5.0, 4.75))
    box(ax, 0.6, 3.4, 8.8, 1.3, "按 P(1) 把「同组」的特征平均 → F′",
        "#E8F5E9", ec=C_OK, fs=12)
    arr(ax, (5.0, 3.35), (5.0, 2.45))
    box(ax, 0.6, 1.1, 8.8, 1.3, "第 2 遍预测  P(2)   ← 最终输出",
        "#E8F5E9", ec=C_OK, fs=12.5, lw=1.9)

    ax.text(5.0, 0.45, "关键:第 1 遍不是答案,是给特征的“重组方案”",
            ha="center", fontsize=10.8, style="italic", color=C_GREY)

    # ---------------- panel 2: what averaging does
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("② 平均会“摊开”错误,让它可见", fontsize=13.5, pad=10)

    ax.text(5.0, 9.35, "设真值是三个独立实例,模型第 1 遍错判 ①=②、②=③",
            ha="center", fontsize=10.8)

    box(ax, 0.6, 7.35, 2.6, 1.15, "①", "#90CAF9", fs=14)
    box(ax, 3.7, 7.35, 2.6, 1.15, "②", "#FFCC80", fs=14)
    box(ax, 6.8, 7.35, 2.6, 1.15, "③", "#A5D6A7", fs=14)
    ax.text(5.0, 6.85, "平均之后:", ha="center", fontsize=11, weight="bold")
    box(ax, 0.6, 5.45, 2.6, 1.15, "① = mean(①,②)", "#BBDEFB", fs=10)
    box(ax, 3.7, 5.45, 2.6, 1.15, "② = mean(①,②,③)", "#FFE0B2", fs=10)
    box(ax, 6.8, 5.45, 2.6, 1.15, "③ = mean(②,③)", "#C8E6C9", fs=10)

    ax.add_patch(FancyBboxPatch((0.6, 1.05), 8.8, 3.55,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.7, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 4.28, "② 被拉向 ①③ 中间,而 ① 和 ③", ha="center", fontsize=11)
    ax.text(5.0, 3.80, "各自被“同一个 ②”污染了一半", ha="center", fontsize=11)
    ax.text(5.0, 3.04, "→ ① 和 ③ 明明判为“不同组”,", ha="center",
            fontsize=11.5, color=C_BAD)
    ax.text(5.0, 2.56, "特征却因为共享 ② 而变得相似", ha="center",
            fontsize=11.5, color=C_BAD, weight="bold")
    ax.text(5.0, 1.95, "→ 第 2 遍看见这个不自洽,更可能推翻", ha="center", fontsize=11)
    ax.text(5.0, 1.42, "平均不消除错误,它把错误摊开", ha="center",
            fontsize=10.8, style="italic", color=C_GREY)

    # ---------------- panel 3: the asymmetry / why it is safe
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("③ 为什么只对“错判”有杀伤", fontsize=13.5, pad=10)

    ax.add_patch(FancyBboxPatch((0.5, 6.15), 9.0, 3.0,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.7, edgecolor=C_OK, facecolor="#E8F5E9"))
    ax.text(5.0, 8.62, "判对了(组内本来就相似)", ha="center",
            fontsize=12, weight="bold", color=C_OK)
    ax.text(5.0, 7.85, "平均 ≈ 去噪", ha="center", fontsize=12)
    ax.text(5.0, 7.05, "→ 第 2 遍仍然判“同组”,稳定", ha="center", fontsize=11)
    ax.text(5.0, 6.55, "经得起平均", ha="center", fontsize=11.5, color=C_OK, weight="bold")

    ax.add_patch(FancyBboxPatch((0.5, 3.05), 9.0, 3.0,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.7, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 5.52, "判错了(组内本来不像)", ha="center",
            fontsize=12, weight="bold", color=C_BAD)
    ax.text(5.0, 4.75, "平均 = 互相污染", ha="center", fontsize=12)
    ax.text(5.0, 3.95, "→ 特征留下不自洽的痕迹", ha="center", fontsize=11)
    ax.text(5.0, 3.45, "经不起平均", ha="center", fontsize=11.5, color=C_BAD, weight="bold")

    ax.add_patch(FancyBboxPatch((0.5, 0.55), 9.0, 2.15,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.5, edgecolor=C_GREY, facecolor="#F5F5F5"))
    ax.text(5.0, 2.08, "与零参数规则的区别", ha="center", fontsize=11.5, weight="bold")
    ax.text(5.0, 1.45, "规则只看图的形状(边在不在三角形里)", ha="center", fontsize=10.5)
    ax.text(5.0, 0.92, "这里还看平均后的特征像不像", ha="center",
            fontsize=10.5, color=C_ACC, weight="bold")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "gfb_slide2_mechanism.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
