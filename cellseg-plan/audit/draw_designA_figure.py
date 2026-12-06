"""Draw the figure for Design A's feature-feedback module.

Produces a 3-panel schematic showing one round of the loop:
  (1) the model's current (wrong) grouping of three adjacent pixels
  (2) same-group feature averaging  -> the wrongly-included member is diluted
  (3) re-scoring after averaging    -> the wrong link loses support

Rendered to PNG + PDF + SVG so it can be inspected and reused.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# CJK support: DejaVu (matplotlib's default) has no CJK glyphs, so every Chinese
# label would render as a blank box. Microsoft YaHei / SimHei are present on this
# machine; DejaVu Sans Mono is kept only as a fallback for ASCII maths strings.
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

C_A = "#4C72B0"      # pixel 1
C_B = "#DD8452"      # pixel 2
C_C = "#55A868"      # pixel 3
C_BAD = "#C44E52"    # wrong link
C_OK = "#8172B3"     # correct link

fig = plt.figure(figsize=(15.5, 5.4), dpi=200)
gs = fig.add_gridspec(1, 3, wspace=0.16, left=0.035, right=0.985, top=0.86, bottom=0.10)


def box(ax, x, y, w, h, text, color, fs=12, alpha=0.85, ec="black", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                linewidth=lw, edgecolor=ec, facecolor=color, alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="black")


def arrow(ax, xy1, xy2, color, lw=2.2, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=16,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle="arc3,rad=%.2f" % rad))


# ---------------------------------------------------------------- panel 1
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(1) 现状:一笔错误的分组\n（模型暂时认为 ① 和 ② 是同一组）", fontsize=13, pad=10)

box(ax, 0.9, 5.6, 2.0, 1.9, "①", C_A, fs=17)
box(ax, 3.5, 5.6, 2.0, 1.9, "②", C_B, fs=17)
box(ax, 6.1, 5.6, 2.0, 1.9, "③", C_C, fs=17)

ax.text(1.9, 8.2, "(1.0, 0.0)", ha="center", fontsize=10.5)
ax.text(4.5, 8.2, "(0.0, 1.0)", ha="center", fontsize=10.5)
ax.text(7.1, 8.2, "(0.0, 1.0)", ha="center", fontsize=10.5)
ax.text(5.0, 9.3, "每个像素的特征向量", ha="center", fontsize=10.5, style="italic")

arrow(ax, (2.95, 6.55), (3.45, 6.55), C_OK, lw=3.0)
ax.text(3.2, 4.55, "同一组", ha="center", fontsize=11, color=C_OK, weight="bold")
arrow(ax, (5.55, 6.55), (6.05, 6.55), C_BAD, lw=3.0)
ax.text(5.8, 4.55, "不是同一组", ha="center", fontsize=11, color=C_BAD, weight="bold")
ax.text(5.8, 3.55, "（③ 是 ② 真正的同伴）", ha="center", fontsize=10.5, color=C_C)

ax.add_patch(FancyBboxPatch((0.75, 0.55), 7.9, 2.35, boxstyle="round,pad=0.10",
                            linewidth=1.6, edgecolor=C_BAD, facecolor="#F7E7E7", alpha=0.95))
ax.text(4.7, 2.45, "当前判断", ha="center", fontsize=11, weight="bold")
ax.text(4.7, 1.72, "① ② 是一组       ③ 单独", ha="center", fontsize=12.5)
ax.text(4.7, 1.00, "② ③ 的相似度 = 1.00（本来最高）", ha="center", fontsize=10.5)

# ---------------------------------------------------------------- panel 2
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(2) 同组特征平均\n（① 的信息被掺进 ②）", fontsize=13, pad=10)

box(ax, 0.9, 5.6, 2.0, 1.9, "①", C_A, fs=17, alpha=0.55)
box(ax, 3.5, 5.6, 2.0, 1.9, "②", C_B, fs=17, alpha=0.55)
box(ax, 6.1, 5.6, 2.0, 1.9, "③", C_C, fs=17, alpha=0.95)

ax.text(1.9, 8.2, "(0.5, 0.5)", ha="center", fontsize=10.5, weight="bold")
ax.text(4.5, 8.2, "(0.5, 0.5)", ha="center", fontsize=10.5, weight="bold")
ax.text(7.1, 8.2, "(0.0, 1.0)", ha="center", fontsize=10.5)
ax.text(5.0, 9.3, "平均之后 ① 和 ② 都变了", ha="center", fontsize=10.5, style="italic")

ax.add_patch(FancyBboxPatch((0.75, 3.55), 5.6, 1.55, boxstyle="round,pad=0.10",
                            linewidth=1.5, edgecolor=C_A, facecolor="#E8EEF7", alpha=0.95))
ax.text(3.55, 4.32, r"mean( (1.0,0.0) , (0.0,1.0) )  =  (0.5, 0.5)",
        ha="center", fontsize=11.5)

ax.annotate("", xy=(4.5, 5.55), xytext=(4.5, 5.15),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8))
arrow(ax, (5.6, 6.3), (7.1, 7.15), C_BAD, lw=2.0, ls="--")
ax.text(7.9, 7.55, "被 ① 污染", ha="center", fontsize=10.5, color=C_BAD,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))
ax.text(6.3, 2.62, "② 不再「纯」了", ha="center", fontsize=10.5, color=C_BAD,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))

ax.add_patch(FancyBboxPatch((0.75, 0.9), 8.3, 1.9, boxstyle="round,pad=0.10",
                            linewidth=1.4, edgecolor="#999999", facecolor="#F2F2F2", alpha=0.95))
ax.text(4.9, 2.15, "关键:\"平均\" 会把组内不匹配的成员稀释掉", ha="center",
        fontsize=11.5, weight="bold")
ax.text(4.9, 1.35, "做对的合并经得起稀释;做错的合并经不起", ha="center",
        fontsize=10.5, style="italic")

# ---------------------------------------------------------------- panel 3
ax = fig.add_subplot(gs[0, 2])
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("(3) 用新特征重新判断\n（错误连接失去支持）", fontsize=13, pad=10)

box(ax, 0.9, 5.6, 2.0, 1.9, "①", C_A, fs=17, alpha=0.55)
box(ax, 3.5, 5.6, 2.0, 1.9, "②", C_B, fs=17, alpha=0.55)
box(ax, 6.1, 5.6, 2.0, 1.9, "③", C_C, fs=17)

arrow(ax, (2.95, 6.55), (3.45, 6.55), C_OK, lw=3.0)
arrow(ax, (5.55, 6.55), (6.05, 6.55), "#BBBBBB", lw=2.4, ls="--")
ax.text(5.8, 8.15, "被推翻", ha="center", fontsize=11, color=C_BAD, weight="bold")

ax.add_patch(FancyBboxPatch((0.75, 3.9), 8.5, 1.5, boxstyle="round,pad=0.10",
                            linewidth=1.5, edgecolor="#333333", facecolor="white", alpha=0.97))
ax.text(5.0, 5.02, "相似度变化", ha="center", fontsize=10.5, weight="bold")
ax.text(5.0, 4.42, "② ③:  1.00  →  0.71   （① ② 也没有变强）", ha="center",
        fontsize=11.5, color=C_BAD)

ax.add_patch(FancyBboxPatch((0.75, 0.9), 8.5, 2.35, boxstyle="round,pad=0.10",
                            linewidth=1.8, edgecolor=C_OK, facecolor="#EDEAF6", alpha=0.97))
ax.text(5.0, 2.98, "于是这一轮更可能判 ② ③ 分开", ha="center", fontsize=11.5, weight="bold")
ax.text(5.0, 2.20, "错误合并 → 稀释 → 下一轮更容易被推翻", ha="center", fontsize=10.5)
ax.text(5.0, 1.35, "规则做不到这一点:\n规则只看图的形状,不看平均后的特征还像不像",
        ha="center", fontsize=10, color="#555555")

# ---------------------------------------------------------------- footer
fig.text(0.5, 0.015,
         "设计 A · 局部联合分区 + 特征反馈     "
         "loop:  特征 → 分组 → 同组平均 → 特征 → 重新分组",
         ha="center", fontsize=11.5, weight="bold")

for ext in ("png", "pdf", "svg"):
    p = os.path.join(OUT, "designA_feature_feedback.%s" % ext)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    print("wrote %s" % p)
plt.close(fig)
