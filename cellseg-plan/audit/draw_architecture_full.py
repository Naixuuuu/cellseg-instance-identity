"""Overall architecture diagram for the paper: SAM2-UNet + all components kept.

Framing (per the PI's decision): earlier components are KEPT in the architecture,
but attributed in the text to the prior work they come from. This figure marks
each component's provenance so the paper can label them honestly:

  [ours]     our contribution
  [prior]    reproduced / adapted from published work, cited
  [std]      standard practice

Rendered to PNG + PDF + SVG, CJK-safe.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = r"cellseg-plan/figures"
os.makedirs(OUT, exist_ok=True)

OURS = "#2E7D32"      # our contribution
PRIOR = "#1565C0"     # cited prior work
STD = "#616161"       # standard
ACC = "#6A1B9A"


def rbox(ax, x, y, w, h, txt, fc, ec, fs=11, lw=1.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.04,rounding_size=0.07",
                                linewidth=lw, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc)


def arr(ax, p1, p2, col="#37474F", lw=1.9):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                                 linewidth=lw, color=col))


def tag(ax, x, y, text, col, fs=8.6):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=col, edgecolor="none"))


def build() -> None:
    fig = plt.figure(figsize=(16.4, 9.6), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97.4, "整体架构:SAM2-UNet + 全部保留的改动",
            ha="center", fontsize=17, weight="bold")
    ax.text(50, 94.6,
            "标注:[本文] = 我们的贡献    [已有] = 复现/适配自已发表工作(正文引用)    [常规] = 标准做法",
            ha="center", fontsize=10.5, color="#37474F")

    # ---------------- input column (left)
    rbox(ax, 3.0, 85.0, 26.0, 6.4,
         "原图(单入口)\nuint8 / uint16 · 1 通道 / 3 通道", "#E3F2FD", STD, fs=10.4, lw=1.4)
    tag(ax, 29.0, 91.6, "常规", STD)

    rbox(ax, 3.0, 75.5, 26.0, 7.4,
         "输入适配:统一到浮点\n单通道复制为 3 通道 · 保留 uint16 精度",
         "#E3F2FD", STD, fs=10.4, lw=1.4)
    tag(ax, 29.0, 83.1, "常规", STD)
    arr(ax, (16.0, 84.9), (16.0, 83.0))

    # ---------------- appearance-conditioned normalization (kept, attributed)
    rbox(ax, 3.0, 63.5, 26.0, 9.6,
         "外观条件化归一化\n由图像统计预测仿射参数 (γ, β)\n不依赖染色标签",
         "#E8F0FE", PRIOR, fs=10.4, lw=2.0)
    tag(ax, 29.0, 73.3, "已有", PRIOR)
    arr(ax, (16.0, 75.4), (16.0, 73.2))
    ax.text(16.0, 61.6, "注:采用已发表的全局统计仿射形式;\n本项目实测「精确分位数秩变换」会使统计量退化",
            ha="center", fontsize=8.4, color=PRIOR, style="italic")

    # ---------------- stain-conditioned modulation (kept, attributed)
    rbox(ax, 3.0, 47.0, 26.0, 11.0,
         "染色条件调制(FiLM)\n染色分类头 → embedding → 调制解码器\n训练可用真标签,推理用预测标签",
         "#F3E5F5", ACC, fs=10.4, lw=2.0)
    tag(ax, 29.0, 58.2, "已有", ACC)
    arr(ax, (16.0, 63.4), (16.0, 58.4))
    ax.text(16.0, 45.2, "注:染色与组织/来源三向混淆,\n正文须限定为「已知染色场景」,不作生物学归因",
            ha="center", fontsize=8.4, color=ACC, style="italic")

    # ---------------- backbone
    rbox(ax, 36.5, 78.0, 27.0, 12.0,
         "Hiera 编码器(SAM2-UNet)\n全量微调 · LayerNorm\nadapter",
         "#E8F0FE", PRIOR, fs=11.0, lw=2.0)
    tag(ax, 63.5, 89.9, "已有", PRIOR)
    arr(ax, (29.2, 79.0), (36.4, 81.0))

    rbox(ax, 36.5, 62.5, 27.0, 12.0,
         "U 形解码器\n多尺度融合", "#EDE7F6", ACC, fs=11.0, lw=2.0)
    tag(ax, 63.5, 74.4, "已有", PRIOR)
    arr(ax, (50.0, 77.9), (50.0, 74.6))

    # ---------------- GFB (ours)
    ax.add_patch(FancyBboxPatch((34.0, 42.5), 32.0, 16.5,
                                boxstyle="round,pad=0.5,rounding_size=0.9",
                                linewidth=3.0, edgecolor=OURS, facecolor="#E8F5E9"))
    ax.text(50.0, 57.0, "★ 组反馈块 GFB", ha="center", fontsize=13, weight="bold", color=OURS)
    ax.text(50.0, 53.6, "每个 2×2 窗口输出 15 类划分概率(K4 读法)",
            ha="center", fontsize=10.4)
    ax.text(50.0, 50.6, "按划分把「同组」特征平均 → 重新预测一遍",
            ha="center", fontsize=10.4)
    ax.text(50.0, 46.9, "环:预测 → 改特征 → 再预测", ha="center",
            fontsize=10.6, color=OURS, weight="bold")
    tag(ax, 66.5, 58.5, "本文", OURS)
    arr(ax, (50.0, 62.4), (50.0, 59.2))

    # ---------------- heads
    rbox(ax, 30.0, 33.5, 17.0, 6.4, "语义头\n→ 前景概率", "#FFF8E1", "#EF6C00", fs=10.2, lw=1.6)
    rbox(ax, 53.0, 33.5, 17.0, 6.4, "边界头\n→ 边界概率", "#FFF8E1", "#EF6C00", fs=10.2, lw=1.6)
    tag(ax, 47.5, 40.6, "常规", STD)
    arr(ax, (42.0, 42.4), (38.5, 40.1))
    arr(ax, (58.0, 42.4), (61.5, 40.1))

    # ---------------- watershed + evaluator
    rbox(ax, 21.0, 23.0, 41.0, 7.4,
         "统一固定参数 watershed(全方法共用,不逐图调参)\n→ 实例标签",
         "#ECEFF1", "#37474F", fs=10.4, lw=1.6)
    tag(ax, 63.0, 26.7, "常规", STD)
    arr(ax, (38.5, 33.4), (38.5, 30.5))
    arr(ax, (61.5, 33.4), (61.5, 30.5))

    rbox(ax, 21.0, 12.5, 41.0, 8.0,
         "修正版评测器(保留实例身份)\n禁止 uint8 · 禁止连通重标记 · 逐图流式",
         "#E8F5E9", OURS, fs=10.6, lw=2.2)
    tag(ax, 63.0, 16.5, "本文", OURS)
    arr(ax, (41.5, 22.9), (41.5, 20.6))

    # ---------------- training-side boxes (right column)
    rbox(ax, 71.5, 47.0, 26.0, 11.0,
         "训练层分层采样\n染色平衡 + 梯度/密度分层\n推理零新增参数、零新增 FLOPs",
         "#F3E5F5", ACC, fs=10.4, lw=2.0)
    tag(ax, 97.5, 58.2, "已有", ACC)
    arr(ax, (63.8, 52.0), (71.4, 52.0))
    ax.text(84.5, 45.2, "注:仅在训练侧,不改变推理接口",
            ha="center", fontsize=8.4, color=ACC, style="italic")

    rbox(ax, 71.5, 30.5, 26.0, 11.5,
         "监督口径\n主监督:语义掩膜\n辅助:由实例掩膜派生的边界/距离目标",
         "#FFF8E1", "#EF6C00", fs=10.4, lw=1.8)
    tag(ax, 97.5, 42.2, "常规", STD)
    ax.text(84.5, 28.6, "注:混合监督,正文必须如实披露",
            ha="center", fontsize=8.4, color="#EF6C00", style="italic")

    rbox(ax, 71.5, 14.0, 26.0, 11.5,
         "统计与验证\n88 个来源分组隔离划分\n来源组 cluster bootstrap",
         "#E8F5E9", OURS, fs=10.4, lw=2.0)
    tag(ax, 97.5, 25.7, "本文", OURS)

    # ---------------- legend / notes at bottom
    ax.text(50.0, 7.6,
            "三条不可动的红线:① watershed 参数全方法统一固定,不逐图调参   "
            "② 原生实例基线(Cellpose3/4、cellSAM)保留各自原生解码器   "
            "③ 评测审计与统计披露不可砍",
            ha="center", fontsize=10.4, color="#B71C1C", weight="bold")
    ax.text(50.0, 4.2,
            "数据事实(实测):1,044 张 / 107,936 实例 / 每图 14–5,500 实例 / "
            "前景占比 0.0088–0.949 / 88 个来源分组 / 染色⊥组织⊥来源三向混淆",
            ha="center", fontsize=9.4, color="#37474F")
    ax.text(50.0, 1.6,
            "标注为「已有」的组件在正文中必须逐一引用来源;标注为「本文」的仅 GFB、修正版评测器与分组统计协议",
            ha="center", fontsize=9.0, color="#616161", style="italic")

    for ext in ("png", "pdf", "svg"):
        p = os.path.join(OUT, "fig_architecture_full.%s" % ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        print("wrote %s" % p)
    plt.close(fig)


if __name__ == "__main__":
    build()
