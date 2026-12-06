"""Three summary figures:
  A. the graph-property innovation (why per-pair decisions amplify errors)
  B. the group-averaging innovation (two passes, error gets spread out)
  C. overall SAM2-UNet modifications + architecture diagram (honest status)

Rendered to PNG + PDF + SVG, CJK-safe.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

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
C_DEAD = "#9E9E9E"


def node(ax, x, y, s, col, r=0.33, fs=11):
    ax.add_patch(Circle((x, y), r, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3))
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, zorder=4)


def seg(ax, p1, p2, col="black", lw=2.2, ls="-", z=2):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, linewidth=lw,
            linestyle=ls, zorder=z, solid_capstyle="round")


def arr(ax, p1, p2, col="black", lw=2.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=lw, color=col, linestyle=ls))


def rbox(ax, x, y, w, h, txt, fc, ec, fs=11, lw=1.5, tc="black", va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.05,rounding_size=0.07",
                                linewidth=lw, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va=va, fontsize=fs, color=tc)


# ==========================================================================
# FIGURE A -- the graph-property innovation
# ==========================================================================
def figure_a() -> None:
    fig = plt.figure(figsize=(15.2, 6.6), dpi=190)
    gs = fig.add_gridspec(1, 3, wspace=0.13, left=0.02, right=0.985, top=0.845, bottom=0.06)

    # --- A1: two steps
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(1) 现在:两个步骤", fontsize=13.5, pad=10)

    ax.text(5.0, 9.3, "第 1 步  模型画一张图", ha="center", fontsize=11.5, weight="bold")
    for i, s in enumerate("①②③"):
        node(ax, 2.2 + i * 2.8, 8.1, s, "#90CAF9")
    seg(ax, (2.2, 8.1), (5.0, 8.1), C_OK, 2.6)
    seg(ax, (5.0, 8.1), (7.8, 8.1), C_OK, 2.6)
    ax.text(5.0, 7.35, "① ② 判「同一」,② ③ 判「同一」", ha="center", fontsize=10.5)
    ax.text(5.0, 6.8, "① 和 ③ 之间没有画线", ha="center", fontsize=10.5, color=C_GREY)

    arr(ax, (5.0, 6.35), (5.0, 5.55))
    ax.text(5.0, 5.15, "第 2 步  数连通块", ha="center", fontsize=11.5, weight="bold")
    for i, s in enumerate("①②③"):
        node(ax, 2.2 + i * 2.8, 4.0, s, "#90CAF9")
    seg(ax, (2.2, 4.0), (5.0, 4.0), C_OK, 2.6)
    seg(ax, (5.0, 4.0), (7.8, 4.0), C_OK, 2.6)
    ax.plot([2.2, 5.0, 7.8], [4.0, 4.5, 4.0], color=C_WARN, lw=2.6,
            linestyle="--", dashes=(4, 2), zorder=5)
    ax.text(5.0, 3.05, "① 和 ③ 被自动连起来了", ha="center", fontsize=10.8, color=C_WARN)
    rbox(ax, 0.6, 1.0, 8.8, 1.6,
         "这个自动补线叫「传递闭包」\n第 2 步是错误被放大的地方",
         "#FFF3E0", C_WARN, fs=11.5, lw=1.7)

    # --- A2: one wrong edge, whole chain collapses
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(2) 一笔错误,整串塌掉", fontsize=13.5, pad=10)

    ax.text(5.0, 9.3, "只在 ③ 和 ④ 之间错画一笔", ha="center", fontsize=11.5)
    for i, s in enumerate("①②③④"):
        node(ax, 1.4 + i * 2.4, 8.0, s, "#90CAF9", r=0.30, fs=10)
    seg(ax, (1.4, 8.0), (3.8, 8.0), C_OK, 2.4)
    seg(ax, (3.8, 8.0), (6.2, 8.0), C_OK, 2.4)
    seg(ax, (6.2, 8.0), (8.6, 8.0), C_BAD, 3.4)
    ax.text(7.4, 8.65, "错!", ha="center", fontsize=11, color=C_BAD, weight="bold")

    arr(ax, (5.0, 7.35), (5.0, 6.65))
    ax.text(5.0, 6.25, "结果", ha="center", fontsize=11.5, weight="bold")
    ax.add_patch(FancyBboxPatch((0.7, 3.5), 8.6, 2.3,
                                boxstyle="round,pad=0.10,rounding_size=0.10",
                                linewidth=2.0, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 5.05, "①②③④ 全被连成一块", ha="center", fontsize=13,
            color=C_BAD, weight="bold")
    ax.text(5.0, 4.25, "4 个实例 → 1 个实例", ha="center", fontsize=12)

    rbox(ax, 0.7, 1.0, 8.6, 2.1,
         "实测最坏:5,130 个实例塌成一个\n(1,044 张图里最坏的那张)",
         "#FFF3E0", C_WARN, fs=11.5, lw=1.7)

    # --- A3: the fix
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(3) 改成「输出划分」就没有第 2 步", fontsize=13.5, pad=10)

    ax.text(5.0, 9.3, "模型直接输出:这几个像素是一组", ha="center", fontsize=11.5)
    ax.add_patch(FancyBboxPatch((0.7, 7.2), 8.6, 1.55,
                                boxstyle="round,pad=0.08,rounding_size=0.08",
                                linewidth=1.6, edgecolor=C_ACC, facecolor="#E8F0FE"))
    ax.text(5.0, 7.98, "2×2 窗口里 4 个像素的划分方式", ha="center", fontsize=11)
    ax.text(5.0, 7.53, "只有 15 种", ha="center", fontsize=13,
            color=C_ACC, weight="bold")

    rbox(ax, 0.7, 4.55, 8.6, 2.35,
         "这 15 种里,不存在\n「①=② 且 ②=③ 但 ①≠③」",
         "#E8F5E9", C_OK, fs=12, lw=1.9)
    ax.text(5.0, 4.12, "→ 矛盾不是被惩罚掉的", ha="center", fontsize=11)
    ax.text(5.0, 3.66, "→ 是根本表示不出来", ha="center", fontsize=11.5,
            color=C_OK, weight="bold")

    rbox(ax, 0.7, 1.0, 8.6, 2.2,
         "结果:没有「自动补线」这个环节\n错误就不会被闭包放大",
         "#E8F5E9", C_OK, fs=11.5, lw=1.7)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_A_graph_innovation.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


# ==========================================================================
# FIGURE B -- the averaging innovation
# ==========================================================================
def figure_b() -> None:
    fig = plt.figure(figsize=(15.2, 6.0), dpi=190)
    gs = fig.add_gridspec(1, 3, wspace=0.13, left=0.025, right=0.985, top=0.845, bottom=0.075)

    # --- B1: two passes
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(1) 跑两遍,第一遍只是「假设」", fontsize=13.5, pad=10)

    rbox(ax, 0.6, 8.2, 8.8, 1.15, "原始特征  F", "#E3F2FD", C_ACC, fs=12)
    arr(ax, (5.0, 8.15), (5.0, 7.4))
    rbox(ax, 0.6, 6.15, 8.8, 1.2, "第 1 遍:每个窗口的 15 类概率", "#FFF8E1", C_WARN, fs=11.5)
    arr(ax, (5.0, 6.1), (5.0, 5.35))
    rbox(ax, 0.6, 4.1, 8.8, 1.2, "把「同组」的特征平均 → F′", "#E8F5E9", C_OK, fs=12)
    arr(ax, (5.0, 4.05), (5.0, 3.3))
    rbox(ax, 0.6, 1.95, 8.8, 1.3, "第 2 遍   ← 最终输出", "#E8F5E9", C_OK, fs=12.5, lw=1.9)
    ax.text(5.0, 1.25, "第 1 遍不是答案,\n是给特征的「重组方案」", ha="center",
            fontsize=10.8, style="italic", color=C_GREY)

    # --- B2: the averaging
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(2) 平均把错误「摊开」", fontsize=13.5, pad=10)

    ax.text(5.0, 9.3, "真值:三个独立实例;模型第 1 遍错判 ①=②、②=③",
            ha="center", fontsize=10.3)
    for i, (s, c) in enumerate(zip("①②③", ["#90CAF9", "#FFCC80", "#A5D6A7"])):
        rbox(ax, 0.7 + i * 3.0, 7.9, 2.5, 0.95, s, c, "black", fs=13, lw=1.3)

    arr(ax, (5.0, 7.8), (5.0, 7.1))
    ax.text(5.0, 6.72, "平均之后", ha="center", fontsize=11, weight="bold")
    rbox(ax, 0.7, 5.3, 2.5, 1.15, "①=mean(①②)", "#BBDEFB", "#555555", fs=9.2, lw=1.2)
    rbox(ax, 3.7, 5.3, 2.5, 1.15, "②=mean(①②③)", "#FFE0B2", "#555555", fs=9.2, lw=1.2)
    rbox(ax, 6.7, 5.3, 2.5, 1.15, "③=mean(②③)", "#C8E6C9", "#555555", fs=9.2, lw=1.2)

    ax.add_patch(FancyBboxPatch((0.6, 1.15), 8.8, 3.8,
                                boxstyle="round,pad=0.09,rounding_size=0.09",
                                linewidth=1.8, edgecolor=C_BAD, facecolor="#FDECEA"))
    ax.text(5.0, 4.42, "② 被拉向 ①③ 中间", ha="center", fontsize=11)
    ax.text(5.0, 3.95, "而 ① 和 ③ 各被「同一个 ②」污染一半", ha="center", fontsize=11)
    ax.text(5.0, 3.18, "→ ① 和 ③ 明明判「不同组」", ha="center", fontsize=11.3, color=C_BAD)
    ax.text(5.0, 2.68, "特征却因为共享 ② 而变像", ha="center",
            fontsize=11.8, color=C_BAD, weight="bold")
    ax.text(5.0, 2.02, "→ 第 2 遍看见这个不自洽,更可能推翻", ha="center", fontsize=10.8)
    ax.text(5.0, 1.52, "平均不消除错误,它把错误摊开", ha="center",
            fontsize=10.8, style="italic", color=C_GREY)

    # --- B3: the asymmetry
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("(3) 只对「错判」有杀伤", fontsize=13.5, pad=10)

    rbox(ax, 0.6, 6.6, 8.8, 2.6,
         "判对了\n组内特征本来就相似\n平均 ≈ 去噪\n→ 第 2 遍仍判「同组」,稳定",
         "#E8F5E9", C_OK, fs=11.3, lw=1.8)
    rbox(ax, 0.6, 3.6, 8.8, 2.6,
         "判错了\n组内特征本来就不像\n平均 = 互相污染\n→ 留下不自洽痕迹,更可能改掉",
         "#FDECEA", C_BAD, fs=11.3, lw=1.8)
    rbox(ax, 0.6, 0.9, 8.8, 2.3,
         "与零参数规则的区别\n规则只看图的形状(边在不在三角形里)\n这里还看平均后的特征像不像",
         "#F5F5F5", C_GREY, fs=10.8, lw=1.5)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_B_averaging_innovation.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


# ==========================================================================
# FIGURE C -- overall SAM2-UNet modifications (honest status)
# ==========================================================================
def figure_c() -> None:
    fig = plt.figure(figsize=(15.6, 8.2), dpi=185)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.10,
                          left=0.02, right=0.985, top=0.90, bottom=0.035)

    # ---------------- left: the architecture
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("整体架构:SAM2-UNet + 仍存活的改动", fontsize=14, pad=12)

    # input
    rbox(ax, 3.4, 9.05, 3.2, 0.62, "原图(单入口,不按染色分支)", "#E3F2FD", C_ACC, fs=9.8, lw=1.3)
    arr(ax, (5.0, 9.02), (5.0, 8.72))

    # encoder
    rbox(ax, 3.2, 7.55, 3.6, 1.1,
         "Hiera 编码器(SAM2-UNet)\n全量微调 · LayerNorm", "#E8F0FE", C_ACC, fs=10, lw=1.5)
    arr(ax, (5.0, 7.52), (5.0, 7.22))

    # decoder
    rbox(ax, 3.2, 5.9, 3.6, 1.25,
         "U 形解码器\n(浅层跳连由编码器提供)", "#F3E5F5", "#6A1B9A", fs=10, lw=1.5)
    arr(ax, (5.0, 5.87), (5.0, 5.57))

    # the surviving modification
    ax.add_patch(FancyBboxPatch((1.15, 3.05), 7.7, 2.45,
                                boxstyle="round,pad=0.09,rounding_size=0.09",
                                linewidth=2.4, edgecolor=C_OK, facecolor="#E8F5E9"))
    ax.text(5.0, 5.08, "★ 唯一仍存活的改动:GFB 组反馈块", ha="center",
            fontsize=11.8, weight="bold", color=C_OK)
    ax.text(5.0, 4.48, "每个 2×2 窗口输出 15 类划分概率", ha="center", fontsize=10.3)
    ax.text(5.0, 4.02, "按划分把同组特征平均 → 再预测一遍", ha="center", fontsize=10.3)
    ax.text(5.0, 3.45, "环:预测 → 改特征 → 再预测", ha="center",
            fontsize=10.5, color=C_OK, weight="bold")
    arr(ax, (5.0, 3.02), (5.0, 2.72))

    # heads
    rbox(ax, 1.5, 1.95, 3.2, 0.72, "语义头 → 前景概率", "#FFF8E1", C_WARN, fs=10, lw=1.4)
    rbox(ax, 5.3, 1.95, 3.2, 0.72, "边界头 → 边界概率", "#FFF8E1", C_WARN, fs=10, lw=1.4)
    arr(ax, (3.1, 1.92), (3.1, 1.42))
    arr(ax, (6.9, 1.92), (6.9, 1.42))

    rbox(ax, 1.5, 0.62, 7.0, 0.78,
         "统一固定参数 watershed → 实例  →  修正版评测器",
         "#ECEFF1", "#37474F", fs=10.2, lw=1.4)

    # ---------------- right: the status table
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("哪些能写进论文、哪些已经不能", fontsize=14, pad=12)

    rows = [
        ("AAM 外观自适应归一化", "已否决", "被 AdaIN(2104.05892) / Region Norm(1911.10375) / 局部统计 BN(2008.07424) 覆盖;且条件信号实测退化", C_DEAD),
        ("MoE 多专家", "已否决", "1,044 张数据量撑不起;且染色标签与组织/来源三向混淆,路由无法归因", C_DEAD),
        ("几何瓶颈跳连", "已否决", "被 SAFViT(2607.27835) 覆盖(浅层跳连不做空间区分 + 注意力门控)", C_DEAD),
        ("实例身份场 IIF(原型内积)", "已否决", "被 MaskFormer(2107.06278) / kMaX-DeepLab(2207.04044) 的公式直接覆盖", C_DEAD),
        ("种子关系推理(逐对判边界)", "已否决", "被 Ceb(2510.09848) 同构实现", C_DEAD),
        ("★ GFB 组反馈块", "存活", "2×2 联合分区(K4)防传递性矛盾 + 同组特征平均重判;先例未查到", C_OK),
        ("修正版评测器", "存活", "58 个合成断言全过;官方评测器缺陷已源码级核实", C_OK),
        ("1,044 张全量审计", "存活", "107,936 实例 / 232 张对角相接并掉 6,448 实例 / 88 来源分组", C_OK),
    ]
    y = 9.15
    for name, status, note, col in rows:
        h = 1.03
        fc = "#E8F5E9" if col == C_OK else "#F5F5F5"
        ax.add_patch(FancyBboxPatch((0.25, y - h), 9.5, h - 0.09,
                                    boxstyle="round,pad=0.05,rounding_size=0.06",
                                    linewidth=1.5, edgecolor=col if col == C_OK else "#BDBDBD",
                                    facecolor=fc))
        ax.text(0.55, y - 0.34, name, fontsize=10.4, weight="bold",
                color=col if col == C_OK else C_GREY, va="top")
        ax.text(9.45, y - 0.34, status, fontsize=10.0, ha="right", va="top",
                color=col if col == C_OK else C_GREY, weight="bold")
        ax.text(0.55, y - 0.70, note, fontsize=8.2, color="#424242", va="top")
        y -= h

    ax.text(5.0, 0.28, "注:「已否决」均经原文核实,不是推测;括号内为 arXiv 编号",
            ha="center", fontsize=8.6, style="italic", color=C_GREY)

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_C_sam_modifications.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    figure_a()
    figure_b()
    figure_c()
