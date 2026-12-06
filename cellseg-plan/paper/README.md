# paper/ — 论文草稿

## 编译

```powershell
pwsh -File compile.ps1
```

产出 `main.pdf`。需要 LaTeX 发行版;本机已装 TinyTeX
(`%APPDATA%\TinyTeX`),`compile.ps1` 会自动找 `pdflatex`。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 论文正文 |
| `refs.bib` | 参考文献。**每条都已核实存在**(arXiv 编号 / DOI 逐条解析),不含任何未核实条目 |
| `compile.ps1` | 一键编译;结束后报告未解析的引用与交叉引用 |
| `main.pdf` | 当前产出(**17 页**) |

## ⚠️ 投稿前必须处理的事

### 1. 所有 `\pend{}` 单元格都是 `0.00`,必须替换成实测值

`\pend` 是 `main.tex` 里定义的红色 `0.00`,用来标记**尚未跑训练**的表格单元格。
涉及的表:

| 表 | 内容 | 需要什么 |
|---|---|---|
| Table (corrected) | 同一批预测在官方/修正两条评测路径下的 PQ 与排名变化 | 重新跑评测,**不需要训练** |
| Table (errors) | SQ / RQ / merge / split 分解 | 跑评测 |
| Table (ablation) | A0–A7 消融 | 训练 |
| Table (interaction) | 2×2 交互项 | 复用消融结果 |
| Table (subgroup) | 按来源组与染色的分层 | 跑评测 + 统计 |
| Table (efficiency) | 参数量 / FLOPs / 显存 / 延迟 |  profiling |

**任何 `\pend` 残留到投稿 PDF 里都是不可接受的。**

### 2. 正文里的数字全部来自实测,来源脚本如下

| 数字 | 来源 |
|---|---|
| 1,044 张 / 107,936 实例 / 39 张标签>255 / 232 张有实例被并 / 88 来源分组 / 前景占比 0.0088–0.949 | `audit/instance_audit.py` |
| **被并实例 6,448 的分账:其中 5,465 来自 1 张坏标注图,其余 983 个分布在 231 张(中位 2、最大 141,HE 占 63.3%)** | `audit/analysis_merge_accounting.py` → `audit/analysis_merge_accounting.json`;说明见 `audit/更正2-合并实例数与尺度口径.md` |
| 语义掩膜与 `instance>0` 逐像素相等,配对 IoU = 1.0000 | 见 `项目状态与决策记录.md` §二 |
| 官方评测器源码行为(uint8 缓冲、`connectivity=2`、只读 `-mask.tif`) | 固定 commit `4f7e50fbfbeeb6b9169c3040419b7da63d6a0004` |
| 对半切 IoU 恰好 = 0.50 / 58 个合成断言 | `audit/synth_cases.py` |
| 级联规模(最坏 5,130 实例) | `audit/falsify_designA_v3_cmp.py` |
| **可用监督随接入尺度**(A=1..32:混合格子 0.0000–81.4861%、信息性 6,379–271,577) | `audit/scale_check/scale_for_gfb.py` → `audit/analysis_scale_for_gfb.json` |
| ~~可用窗口 14.74%、信息性 13.12%~~ **已作废** | ~~`analysis_informative_fixed.py`~~ 有下标 bug;见 `audit/更正-信息性窗口数字作废.md` |
| 重叠窗口一致率 100.000000%(870,444 次) | `audit/analysis_window_agreement.py` |
| 剪枝盲区(0% / 1.17% / 5.02% / 15.11%) | `audit/analysis_triangle_blindspot.py` |
| GT 接触图结构(42.95% 孤立 / 34.03% 链状 / 23.02% 含三角形) | `audit/analysis_graph_structure.py` |

### 3. 已知的诚实边界(正文已写,不要改成更强的说法)

- 审计结论**限定到所核实的版本、入口与 demo**,**不**能推广为"原论文数字无效";
- "对半切匹配"是**该实现**用 `>=` 的行为;原始 PQ 定义为**严格大于**;
- 剪枝对比是在 **GT 图**上做的,**未在真实预测上复验**;
- 来源分组是**由文件名推断**,不是已核实的独立生物学单位;
- 先例检索**只有 arXiv 单源**(Semantic Scholar / PubMed 的 key 未配置),不声称首次;
- **划分头接在解码器最细特征 1/4 上,对应掩膜聚合 A=4**(混合格子 4.8816%、可用窗口 561,922、信息性窗口 181,769)。
  1/2(A=2)标签更干净(0.2445% / 271,577),但需要 ×2 上采样,仅作可选变体。
  这个位置是**实测选出来的,不是设计偏好**,改动位置必须重跑 Table (scale) 那一节。

### 4. 图

**论文实际引用的图只有 4 张**(以 `main.tex` 的 `\includegraphics` 为准)。其余是历史版本/备选,保留可回溯,但**不进 PDF**。

| 图 | 文件 | 生成脚本 | 状态 |
|---|---|---|---|
| **整体架构**(Figure `fig:arch`) | `../figures/fig_arch_A2.pdf` | `audit/draw_arch_A2.py` | ✅ GFB 标 **1/4 = A=4**,解码器列 up1 1/16 → up2 1/8 → up3 1/4 |
| **单行道 vs 闭环** | `../figures/fig_loop_innovation.pdf` | `audit/draw_loop_figure_v2.py` | ✅ |
| **模块细节:联合分区头** | `../figures/fig_module_partition.pdf` | `paper/make_paper_figures.py` | ✅ |
| **模块细节:重平均与一致性** | `../figures/fig_module_average.pdf` | `paper/make_paper_figures.py` | ✅ |
| 旧版整体架构(gpt-image 位图) | `../figures/arch_final.pdf` | gpt-image 生成 | ❌ 弃用:图内 up1 标 1/32、GFB 标 "mask stride 2" |
| U 型架构图(备选) | `../figures/fig_unet_trueU.pdf` | `audit/draw_unet_trueU.py` | ❌ 图内 GFB 标 "1/2 分辨率",已过时 |
| U 型架构图(备选) | `../figures/fig_unet_architecture.pdf` | `audit/draw_unet_architecture.py` | ❌ 未用 |
| gpt6 架构位图 | `../figures/fig_unet_architecture_gpt6.pdf` | gpt6 生成 | ❌ 未用 |

> ⚠️ **图与正文的尺度必须一致**:正文定案是 **1/4(A=4,混合格子 4.8816%)**。
> 图里出现 "1/2 分辨率" 或 "mask stride 2" 都是错的——要么改图,要么不用。

改图:编辑对应脚本后重跑,再跑 `compile.ps1`。
