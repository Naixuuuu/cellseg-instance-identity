"""Figure: how per-window labels are read, and why overlapping windows cannot
conflict.

Shows a small coarse grid (each cell = a stride-s block of pixels), two
overlapping 2x2 windows, and the label each reads INDEPENDENTLY from the same
global instance mask. The shared cells are seen identically by both windows
because both read the same mask -- no cross-window bookkeeping exists or is
needed.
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

C_A = "#1565C0"
C_B = "#EF6C00"
C_OK = "#2E7D32"
C_BAD = "#C62828"

# coarse grid: each entry is the majority instance id of that cell
GRID = [
    [3, 3, 3, 7, 7],
    [3, 3, 7, 7, 7],
    [3, 7, 7, 7, 9],
    [7, 7, 7, 9, 9],
    [7, 7, 9, 9, 9],
]
COL = {3: "#BBDEFB", 7: "#FFE0B2", 9: "#C8E6C9"}


def rbox(ax, x, y, w, h, txt, fc, ec, fs=11, lw=1.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.06,rounding_size=0.08",
                                linewidth=lw, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc)


def build() -> None:
    fig = plt.figure(figsize=(15.4, 6.8), dpi=190)
    gs = fig.add_gridspec(1, 3, wspace=0.14, left=0.025, right=0.985, top=0.84, bottom=0.075)

    # ---------------- panel 1: the grid and the two windows
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(1) 全局实例掩膜(下采样后,每格 = 一个块)", fontsize=13, pad=10)

    cell = 1.15
    x0, y0 = 1.5, 4.6
    n = len(GRID)
    for r in range(n):
        for c in range(n):
            v = GRID[r][c]
            ax.add_patch(Rectangle((x0 + c * cell, y0 + (n - 1 - r) * cell), cell, cell,
                                   facecolor=COL[v], edgecolor="white", linewidth=1.6))
            ax.text(x0 + c * cell + cell / 2, y0 + (n - 1 - r) * cell + cell / 2,
                    str(v), ha="center", va="center", fontsize=11)

    # window A = cells (0,0),(0,1),(1,0),(1,1)   -> rows/cols 0..1
    def win_rect(r, c, col, tag, tx, ty, lw=2.6, ls="-"):
        ax.add_patch(Rectangle((x0 + c * cell, y0 + (n - 1 - r - 1) * cell), 2 * cell, 2 * cell,
                               facecolor="none", edgecolor=col, linewidth=lw, linestyle=ls, zorder=6))
        ax.text(tx, ty, tag, ha="center", va="center", fontsize=11.5,
                color=col, weight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                          edgecolor=col, linewidth=1.4))

    win_rect(0, 0, C_A, "窗口 A", 1.05, 9.35)
    win_rect(0, 1, C_B, "窗口 B", 8.6, 9.35, ls="--")

    ax.text(5.0, 3.1, "每格里的数字 = 该块的实例编号\n格子来自全局掩膜,编号全局唯一",
            ha="center", fontsize=10.4, color="#37474F")
    ax.text(5.0, 2.0, "窗口 A 与 窗口 B 重叠 2 个格子\n(图中蓝色实框与橙色虚框的交集)",
            ha="center", fontsize=10.4)
    ax.text(5.0, 1.0, "标签是各自独立读的\n窗口之间不传递任何信息",
            ha="center", fontsize=11, color=C_OK, weight="bold")

    # ---------------- panel 2: the labels each window reads
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(2) 两个窗口各自读到的标签", fontsize=13, pad=10)

    rbox(ax, 0.6, 7.5, 8.8, 1.9,
         "窗口 A 读到  [3, 3, 3, 7]\n编号相同 → 分组  {012}{3}",
         "#E8F0FE", C_A, fs=11.5, lw=2.0)
    rbox(ax, 0.6, 5.1, 8.8, 1.9,
         "窗口 B 读到  [3, 7, 7, 7]\n编号相同 → 分组  {0}{123}",
         "#FFF3E0", C_B, fs=11.5, lw=2.0)

    ax.text(5.0, 4.35, "两个窗口的标签【不同】—— 这很正常,\n因为 3 和 7 在两个窗口里的位置不同",
            ha="center", fontsize=10.6, color="#37474F")

    rbox(ax, 0.6, 1.2, 8.8, 2.6,
         "但它们对【共用的 2 个格子】的判定\n一定一致 —— 因为两边读的是同一张掩膜",
         "#E8F5E9", C_OK, fs=11.2, lw=2.0)

    # ---------------- panel 3: why no conflict is possible
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(3) 为什么不可能冲突", fontsize=13, pad=10)

    rbox(ax, 0.6, 7.0, 8.8, 2.3,
         "标签 = f(该窗口 4 个格子的实例编号)\n只依赖全局掩膜,与其它窗口无关",
         "#F3E5F5", "#6A1B9A", fs=11.2, lw=1.9)

    ax.text(5.0, 6.3, "→ 没有\"跨窗口协商\"这个环节", ha="center",
            fontsize=11.5, weight="bold")
    ax.text(5.0, 5.6, "→ 也就不存在\"跨窗口标签重复或冲突\"", ha="center",
            fontsize=11.5, weight="bold", color=C_OK)

    rbox(ax, 0.6, 2.4, 8.8, 2.8,
         "跨窗口一致性由三层负责:\n"
         "① 全局掩膜:编号唯一\n"
         "② 窗口重叠:每格被 4 个窗口覆盖\n"
         "③ 最后的分组步骤",
         "#ECEFF1", "#37474F", fs=10.6, lw=1.6)

    rbox(ax, 0.6, 1.0, 8.8, 1.1,
         "第 ② 层是经验性的,全局一致性未证明",
         "#FDECEA", C_BAD, fs=10.2, lw=1.5)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_window_labels.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
