# tables_v1 数字来源与待办清单

对应文件:`cellseg-plan/paper/tables_v1.tex`(片段,`\input` 到 `main.tex` 前导之后即可)。
**用法:** 把 `main.tex` 中对应的 11 个 `table` 块和 4 个 `figure` 块**替换**为本文件中的同名块(不要追加,否则 label 会重复);`\tbd` / `\tabnote` 的定义在文件开头,也可移到前导。
本文件只记录来源、口径、待测格与不一致项;**未改动 `main.tex`、`main-zh.tex`、任何脚本或数据**。
> 行号说明:下文 `main.tex` 行号按 **2026-11-07 11:32 的 1,250 行版本**;若主文件再改,以引用的文本为准重核。

---

## 0. 一句话结论

- 11 个 `table` 环境 + 4 个 `figure` 图注已按 `main.tex` 的顺序全部重写。
- 共 **175 个数值格**已填(定义见 §7):其中 **59 个**来自第一轮实验结果(含派生量),**116 个**来自审计 / 合成 / 仿真。
- 还剩 **49 个 `\tbd` 宏**,覆盖 **80 个表格单元**;另有 **4 处**表注 / 图注中的说明性 `\tbd`。全文没有任何 `\pend` 使用。
- 三处指定一致性检查:**Δ 通过、A1/A7 通过、0.2352/0.3378 通过**。
- 额外发现 **5 条不一致 + 1 条措辞提醒**,见 §5(最重要的两条是 `tab:cascade` 的 1,038 vs 1,044,以及 A0/A4 的排序交换)。
- 第一轮全部模型数字已标注为 **pilot protocol v1**,并被 v2 取代;v2 终值未到,表注写明 "final numbers pending"。

---

## 1. 协议状态(必须先读)

`cellseg-plan/experiments/结果-第一轮.md` 的数字是 **协议 v1 的试跑**,不是终值。该文件自述所有数字来自 `/home/waas/cellseg/work/eval_*/summary.json`,由 `cloud/collect_eval.py` 汇总;本文档只引用该文件,不再追到远端 summary(本项目内没有这些文件)。该文件 §6.5–§6.5.2 已确认:

- v1 训练不稳定,崩溃不限于 GFB:
  - A6:0.3378 / 0.1339(两次,2.5×)
  - B0(vanilla,无 GFB):0.2788 / 0.1823(两次,1.5×)
  - A5:0.3294 / 0.2806 / 0.1490(三次,2.2×)
- 因此 **v1 数字只作 pilot,不进论文终表**(原文 §6.5.2 末句)。
- `main.tex` 已经同步加入"不稳定 / v2 重跑"叙述:摘要第 89–93 行、引言第 184–187 行、Discussion 第 1160–1171 行;表注与这些表述一致。
- v2 协议(已上线):lr **5e-5**、linear warmup **100 步**、**per-step cosine**、边界 BCE pos_weight **10**(v1 为 25)。
- v2 全矩阵 **B0/A0/A2/A4/A5/A6 × 3 种子** 正在四台机器上重跑;终值未到。

`tables_v1.tex` 的处理方式是**保留 v1 可得数字 + 明确标注状态**,没有把 v1 数字伪装成终值:

- `tab:corrected`、`tab:errors`、`tab:ablation`、`tab:interaction`、`tab:subgroup` 的每个表注都含:
  - `pilot protocol v1, single seed, superseded by v2 (warmup + lower LR); final numbers pending`
  - `single seed (1024), 20 epochs, test split (155 tiles); 3-seed means in progress`
- `tab:ablation` 表注额外列出 A0/A5/A6/B0 的 pilot 种子散度,以及 val(201 张)的单种子 PQ。
- `tab:corrected` 表注额外列出 gap compression(A2−A0 / A5−A0 / A6−A5)和 B0 的两次 pilot 值。

**待作者决定:** 如果 v2 终值在投稿前到齐,把 §5 清单中的 v1 数字整批替换;如果没到齐,建议把 v1 pilot 移到附录,主表全部用 `\tbd{v2 rerun}`。当前文件选择的是"保留 + 标注",因为这样审稿人能看到已有证据,也不会把 pilot 误读为终值。

---

## 2. 逐表来源

### `tab:cohort`(Cohort-level audit)

| 值 | 来源 / 字段 |
|---|---|
| 1,044 / 1 / 1,043;107,936 / 5,500 / 102,436 | `audit/analysis_merge_accounting.json` → `all_tiles.tiles`, `excluding_degenerate.tiles`, `degenerate_tiles[0].n_labels`, `all_tiles.total_labels`, `excluding_degenerate.total_labels` |
| 232 (22.22%) / 1 / 231 (22.15%) | `all_tiles.tiles_affected`, `tiles_affected_pct`;`excluding_degenerate.*` |
| 6,448 / 5,465 / 983 | `all_tiles.instances_merged`, `degenerate_tiles[0].merged_by_8conn`, `excluding_degenerate.instances_merged` |
| 5,463 / 5,463 / 0 | `all_tiles.instances_merged_by_4conn_only`, `degenerate_tiles[0]` 的 4-连通分账(5,500−37),`excluding_degenerate.instances_merged_by_4conn_only` |
| 985 / 2 / 983 | `all_tiles.instances_merged_by_diagonal_only`, `degenerate_tiles[0]`(37−35),`excluding_degenerate.instances_merged_by_diagonal_only` |
| 中位 2 / -- / 2;最大 5,465 / 5,465 / 141 | `all_tiles.merged_per_affected_tile_median/max`, `excluding_degenerate.*` |
| H&E 6,087 / 5,465 / 622 (63.3%) | `per_stain_all.HE.instances_merged`, `per_stain_excluding_degenerate.HE.instances_merged`;622/983 = 63.28% |

状态:**deterministic audit**(全部 1,044 张发布掩膜),无训练、无种子。表注已写。
恒等式已在 JSON 上复核:5,465+983=6,448;5,463+985=6,448;5,500−35=5,465;5,500−37=5,463;107,936−5,500=102,436;5,465+622=6,087。

### `tab:synth`(Synthetic assertions)

来源:`audit/synth_cases.py`(运行输出 `PASSED 58 / 58`)+ `corrected_eval.py`。表内 18 行是 **case**,不是 assertion 数;一个 case 可以含多个 `check()`。所有 "Expected" 是测试期望,不是实验结果。状态:deterministic unit tests,无数据、无种子。表注已写。

### `tab:cascade`(False-link propagation)

来源:`audit/falsify_designA_v3_cmp.py` → `audit/falsify_designA_v3_cmp.json`,取 `grid.M0_cc|0.01`、`M0_cc|0.05`、`M0_cc|0.10`、`M0_cc|0.20` 的 `mean_lost` 与 `worst_lost`:

- mean:1.5173 → 1.52;4.4143 → 4.41;8.1753 → 8.18;14.1040 → 14.10
- worst:393;1,938;3,615;5,130

状态:deterministic simulation on GT-derived graphs,无模型、无种子。
**注意:** JSON 的 `n_tiles` 是 **1,038**,不是 `main.tex` 写的 1,044(见 §5.1)。

### `tab:scale`(Usable supervision vs A)

来源:`audit/scale_check/scale_for_gfb.py` → `audit/analysis_scale_for_gfb.json` → `rows[*]`:

- `agg`, `stride`, `mixed_cell_pct`, `instances_per_cell`
- `usable_pct_of_all`, `informative_pct_of_all`, `total_windows`(窗口计数由同一次运行给出;JSON 存百分比与总数)
- 主表数值与 JSON 一致:A=4 为 4.8816% / 1.1730 / 561,922 usable / 181,769 informative;A=1 informative 6,379;A=2 informative 271,577;A=32 mixed 81.4861%。
- 表注里的 "informative share is 2.3148% at A=4" 来自 `informative_pct_of_all`。

状态:deterministic measurement over all 1,044 tiles,无模型、无种子。口径 **1/4 = A=4**,不是 A=2;表注已写。

### `tab:corrected`(Same predictions, two paths)

来源:`experiments/结果-第一轮.md` §一(test,155 张),列 **PQ 修正** 与 **PQ 官方**:

| 行 | pinned(官方) | corrected(修正) | Δ = corrected − pinned |
|---|---|---|---|
| A0 | 0.1342 | 0.2053 | +0.0711 |
| A2 | 0.1841 | 0.2819 | +0.0978 |
| A4 | 0.1266 | 0.2146 | +0.0880 |
| A5 | 0.2309 | 0.3294 | +0.0985 |
| A6 | 0.2352 | 0.3378 | **+0.1026** |

- 排名只在 A0–A6 内计算:pinned 为 A6>A5>A2>A0>A4,corrected 为 A6>A5>A2>A4>A0;唯一交换是 **A0/A4**。
- 状态:**pilot protocol v1, single seed (1024), 20 epochs, test split (155 tiles);superseded by v2;final numbers pending;3-seed means in progress**。
- 待测行(A1 / U-Net / SAM2-UNet / B0 / Cellpose3 / Cellpose4 / cellSAM)全部 `\tbd`;B0 = vanilla SAM2-UNet + 固定分水岭(无 GFB 侧支路),是 **SAM2-UNet 行的候选来源**,两次 v1 pilot 为 0.2788 / 0.1823,因此不填单值。
- 表注还包含 gap compression:A2−A0 0.0766→0.0499(−35%)、A5−A0 0.1241→0.0967(−22%)、A6−A5 0.0084→0.0043(−49%),以及 mIF 4 张 / 0.0052 的提示。

### `tab:errors`(Error decomposition)

来源:`结果-第一轮.md` §一,列 **SQ 修正**、**RQ 修正**、**Dice**:

- A0 0.6296 / 0.3114 / 0.6130
- A2 0.6511 / 0.4184 / 0.6719
- A4 0.6366 / 0.3274 / 0.5926
- A5 0.6739 / 0.4821 / 0.6785
- A6 0.6727 / 0.4924 / 0.6921

Merge / Split / Fn-from-merge **不在** `结果-第一轮.md` 的汇总里,保持 `\tbd{pending}`;U-Net / SAM2-UNet 整行 `\tbd{not run}`。状态:v1 pilot,单种子;表注已写。

### `tab:ablation`(A0–A7)

来源:`结果-第一轮.md` §一 **PQ 修正** 列:A0 0.2053、A2 0.2819、A4 0.2146、A5 0.3294、A6 0.3378。A1(motif pruning)与 A7(同参数密模型)未跑,分别 `\tbd{pending v2 A0}` / `\tbd{not run}`。

表注额外给出:

- pilot 种子散度:A0 0.2053/0.2198/0.2484(reported 0.2245±0.0220);A5 0.3294/0.1490/0.2806(reported 0.2530±0.0755);A6 0.3378/0.1339; B0 0.2788/0.1823。
- A5 seed 1025 崩溃 → 第一轮 "A5 比 A0 高 0.12" 作废;均值差 +0.0285 vs A5 sd 0.0755。
- vanilla B0 也崩(1.5×)→ 崩溃不是 GFB 特有。
- val(201 张,同 seed,corrected PQ):A0 0.2987、A2 0.3614、A4 0.3080、A5 0.4017、A6 0.4034。

状态:v1 pilot,单种子;表注已写 "superseded by v2; final numbers pending"。

### `tab:interaction`(2×2 interaction)

来源:`结果-第一轮.md` §三.3;值 PQ₁₁=0.3294(A5)、PQ₁₀=0.2819(A2)、PQ₀₁=0.2146(A4)、PQ₀₀=0.2053(A0);`I = 0.3294 − 0.2819 − 0.2146 + 0.2053 = +0.0382` 已复算。状态:v1 pilot,单种子;表注已写。

### `tab:blindspot`(Structure-only rule limit)

来源:`audit/analysis_triangle_blindspot.py` → `audit/analysis_triangle_blindspot.json` → `rates.0.01/0.05/0.10/0.20`:

- `false_edges`:1,575 / 4,610 / 8,822 / 17,472
- `false_edges_in_triangle`:0 / 54 / 443 / 2,640
- `survive_pruning_pct`:0.0 / 1.171366… / 5.021537… / 15.109890… → 表内 0.00 / 1.17 / 5.02 / 15.11
- `closed_false_triangles`:0 / 18 / 152 / 1,037
- `tiles` = 1,038

状态:deterministic simulation on GT graphs;表注已写 "not a re-measurement on real predictions"。

### `tab:subgroup`(Per-stain test breakdown)

来源:`结果-第一轮.md` §6.5.1(A6 的 test 按染色拆分):

| Subgroup | n(test) | A6 PQ |
|---|---|---|
| 10×Genomics_HE | 33 | 0.3965 |
| HE | 60 | 0.3271 |
| DAPI | 30 | 0.3868 |
| ssDNA | 28 | 0.2864 |
| **mIF** | **4** | **0.0052** |

- 五组 n 相加 = 33+60+30+28+4 = **155**,正好是 test split。
- 五组 PQ 按 n 加权 = 0.3377709677… → **0.3378**,与 All 行的 A6 test PQ 完全一致(已复算)。
- All 行 A0 baseline = 0.2053(§一);Δ = 0.3378−0.2053 = **+0.1325**;CI 未算,`\tbd{CI}`。
- 原表用的 1,044 / 405 / 303 / 276 / 60 是 **cohort** 计数,不是 test 计数;本表已改成 test 计数,并把 H&E 拆成 10×Genomics H&E(33)+ H&E(60)。
- 状态:v1 pilot,单种子;表注已写 "single seed ...; 3-seed means in progress" 和 "mIF (n=4) is an outlier subgroup; per-stain breakdown is reported separately"。
- 待测:每行的 A0 per-stain PQ(`\tbd{A0}`)和 group-resampled 95% CI(`\tbd{CI}`)。

### `tab:efficiency`(Cost)

无运行数据;params / FLOPs / peak mem / latency 全部 `\tbd{not run}`。表注给出 profiling 口径(同分辨率 352×352、同 batch、同分水岭参数、同设备、含后处理),并说明 `main.tex` 里的 216.5M/4.5M 是配置计数,不是 profiling 结果。状态:no run,no seed。

---

## 3. 三处指定一致性检查

### 3.1 `tab:corrected` 的 Δ 列

- 表内 A6 行:`PQ (pinned)=0.2352`,`PQ (corrected)=0.3378`,`Δ=+0.1026`。
- 计算:0.3378 − 0.2352 = **0.1026**(二进制浮点为 0.10259999999999997,四位小数即 0.1026)。
- 与 `main.tex` 第 953 行原值 **+0.1026** 一致。
- **结论:通过。** 表注也写了 `$0.3378-0.2352=+0.1026$`。

### 3.2 `tab:ablation` 的 A1/A7 不能留 `\pend`

- `main.tex` 第 1011/1016 行原本是文字 `not run`,不是 `\pend`;但任务要求必须用 `\tbd`。
- `tables_v1.tex` 中 A1 = `\tbd{pending v2 A0}`,A7 = `\tbd{not run}`;全文没有出现 `\pend`。
- **结论:通过。** 注意 A1 不是训练组,它依赖 A0 的 v2 预测图;A7 是独立的 dense model,需要单独训练。

### 3.3 正文 "0.2352 / 0.3378" 与表一致

- `main.tex` 第 953 行表格:`0.2352`(pinned)、`0.3378`(corrected)。
- `main.tex` 第 958–959 行正文:`score $0.2352$ under the pinned path and $0.3378$ under the corrected one`。
- `结果-第一轮.md` §一 A6:`PQ 修正 = 0.3378`,`PQ 官方 = 0.2352`。
- **结论:通过。** 三处数值与方向完全一致;本文件没有改正文。

> 注意:3.3 只核对这两个值;正文 "preserving the ordering" 与 A0/A4 排序交换是另一件事,见 §5.2。

---

## 4. `\tbd` 与 `\tabnote` 宏

文件开头定义:

```latex
\newcommand{\tbd}[1]{\textcolor{orange}{\textit{[tbd: #1]}}}
\newcommand{\tabnote}[1]{\par\smallskip{\footnotesize\raggedright\noindent #1\par}}
```

- `\tbd` 不复用 `\pend`;参数写原因,例如 `\tbd{v2 rerun}`、`\tbd{not run}`、`\tbd{pending}`、`\tbd{CI}`、`\tbd{A0}`。
- `\tabnote` 只用于统一表注排版;若目标期刊模板已有表注环境,可删掉这个宏,把 `\tabnote{...}` 换成普通 `\footnotesize` 段落。
- 表格内 `\tbd` 统计:**49 个宏,覆盖 80 个单元**:
  - `tab:corrected` 7 个(每行 `\multicolumn{4}`)→ 28 格
  - `tab:errors` 17 个(15 个单格 + 2 个 `\multicolumn{6}`)→ 27 格
  - `tab:ablation` 2 个 → 2 格
  - `tab:subgroup` 11 个 → 11 格
  - `tab:efficiency` 12 个 → 12 格
- 另有 4 处说明性 `\tbd`(`tab:errors` 表注 1、`tab:subgroup` 表注 2、`tab:efficiency` 图注 1),不是待填单元。

---

## 5. 额外发现(不改正文,只记录)

### 5.1 `tab:cascade` 的 1,038 vs 1,044

- `main.tex` 第 635 行 caption 写 **"all 1,044 tiles"**。
- `falsify_designA_v3_cmp.json` 的 `n_tiles` 是 **1,038**(四个 rate 都是 1,038);`analysis_triangle_blindspot.json` 的 `tiles` 也是 1,038。
- `tables_v1.tex` 的表注用 1,038,并在表注里标了 discrepancy。
- **需要作者:** 确认少掉的 6 张是"没有 radius-2 linkable pair"还是别的原因;若正文保留 1,044,需加一句解释,否则改成 1,038。

### 5.2 A0/A4 排序交换(比 0.2352/0.3378 更重要的不一致)

- 同一批预测、两条路径下:
  - corrected:A6 0.3378 > A5 0.3294 > A2 0.2819 > **A4 0.2146 > A0 0.2053**
  - pinned:A6 0.2352 > A5 0.2309 > A2 0.1841 > **A0 0.1342 > A4 0.1266**
- 即 **A0 与 A4 交换排名**;A0 在 corrected 下从第 4 掉到第 5,A4 从第 5 升到第 4。
- `main.tex` 第 964 行说 pinned path "preserving the ordering in this run";对 **全 A0–A6** 不成立,只对 A0/A2/A5 成立。
- `结果-第一轮.md` 第 44 行说 "排序本轮未变(A6>A5>A2>A4>A0)" 也不对:这是 corrected 的顺序,pinned 的顺序是 A6>A5>A2>A0>A4。
- `tables_v1.tex` 在 `tab:corrected` 里用 `$4\to5$` / `$5\to4$` 如实标出,并在表注里写 "the A0/A2/A5 order is unchanged"。
- **建议:** 正文改成 "the ordering of A0/A2/A5 is preserved, while A0 and A4 swap" 或直接把 rank 交换作为结果报告。

### 5.3 informative 范围 0.005–2.3% 与 JSON 的 2.4428%

- `main.tex` 摘要第 81 行、引言第 178 行写 informative share "from 0.005% to 2.3%"。
- `analysis_scale_for_gfb.json` 的 `informative_pct_of_all`:
  - A=1 0.005
  - A=2 0.8553
  - A=3 1.4919
  - **A=4 2.3148**
  - **A=6 2.4428(全表最大)**
  - A=8 1.7864
  - A=16 0.7789
  - A=32 1.3211
- 如果 "2.3%" 指选定的 A=4,数值对(2.3148→2.3);如果指"A 变化时的范围",最大值是 **2.44%**,不是 2.3%。
- **建议:** 把 "from 0.005% to 2.3%" 改成 "0.005% at A=1 and 2.31% at the chosen A=4 (maximum 2.44% at A=6)" 或缩小措辞范围。

### 5.4 subgroup 表原来的 1,044 是 cohort,不是 test

- 原表 `All (group-resampled) 1,044`、H&E 405、DAPI 303、ssDNA 276、mIF 60 都是 **cohort** 计数;但 test split 只有 **155 张**。
- 本文件已改用 `结果-第一轮.md` §6.5.1 的 test 计数:155 / 33 / 60 / 30 / 28 / 4,并把 H&E 拆成 10×Genomics H&E + H&E。
- 这样五组相加 = 155,且加权 PQ = 0.3378,与 All 行自洽。
- **需要作者:** 正文若还写 "H&E 405" 等 cohort 数,要改成 test 数或明确标 "cohort"。

### 5.5 A5 的 sd = 0.0755 对不上三个种子

- `结果-第一轮.md` 给 A5 三个 test PQ:0.3294 / 0.1490 / 0.2806,mean 0.2530,reported **0.0755**。
- 复算:population sd(ddof=0)= **0.07619**;sample sd(ddof=1)= **0.09331**。0.0755 与两者都不吻合。
- A0 三个值 0.2053 / 0.2198 / 0.2484:population sd = 0.01791,sample sd = 0.02193;reported 0.0220 与 sample sd 基本一致(四位小数 0.0219,差 0.0001)。
- **建议:** 作者确认 A5 的 0.0755 是哪种口径/是否有第四个值;若按 sample sd,应改为 0.0933;若按 population sd,应改为 0.0762。当前表注按原文引用 0.0755,没有擅自改。

### 5.6 "3-seed means in progress" 的措辞

- v1 的 A0/A5 已有 3 个种子,A2/A4/A6 只补到第 2 个;B0 3 个;v2 终值全部未到。
- 表注写 "3-seed means in progress" 指的是 **v2 终值**;同时给出了 v1 的 A0/A5 三个种子,不矛盾,但读者可能误读。
- **建议:** v2 终值到齐后,把 "in progress" 改成具体 mean±sd;若终值未到,保留现在的写法并靠 "pilot v1" 限定。

---

## 6. 需要作者最终填的清单

### 6.1 v2 终值替换(优先级最高)

- [ ] `tab:corrected` A0–A6 的 pinned / corrected / Δ / rank:用 v2 三种子 mean±sd(或 mean)替换 v1 pilot。
- [ ] `tab:errors` A0–A6 的 SQ / RQ / Dice:同上。
- [ ] `tab:ablation` A0–A6 的 PQ:同上。
- [ ] `tab:interaction` 的四个 PQ 与 I:同上。
- [ ] `tab:subgroup` 的 All 与五组 A6 PQ:同上(v2 的 per-stain 结果)。
- [ ] 所有表注的 "pilot protocol v1 ... final numbers pending" 改成 "protocol v2, 3 seeds"。
- [ ] 决定 v1 pilot 是删除、移到附录,还是保留为 "pilot" 对照。

### 6.2 新跑的实验

- [ ] **B0** v2 三种子:填入 `tab:corrected` 的 B0 行;决定 `SAM2-UNet` 行是否直接用 B0 作为 instantiation。
- [ ] **A1**(motif pruning):用 v2 A0 的预测图 → 图剪枝 → 重新出实例 → 评测;填 `tab:corrected` A1 行与 `tab:ablation` A1 PQ。这是 D3 的生死线。
- [ ] **A7**(同参数密模型):训练后填 `tab:ablation` A7。
- [ ] **U-Net / SAM2-UNet / Cellpose3 / Cellpose4 / cellSAM**:预测 + 两条评测路径;填 `tab:corrected` 对应行。U-Net/SAM2-UNet 还要填 `tab:errors`。
- [ ] **Merge / Split / Fn-from-merge**:让评测器导出 per-object event 表;填 `tab:errors` 的 15 个 `\tbd{pending}`。
- [ ] **Per-stain A0**:填 `tab:subgroup` 的 5 个 `\tbd{A0}`。
- [ ] **Group-resampled 95% CI**:填 `tab:subgroup` 的 6 个 `\tbd{CI}`(All + 5 组)。
- [ ] **Efficiency profiling**:params / FLOPs / peak mem / latency,3 个模型;填 `tab:efficiency` 的 12 个 `\tbd{not run}`。

### 6.3 正文/表注一致性(不改 `main.tex`,只列出)

- [ ] `tab:cascade` 1,038 vs 正文 1,044(§5.1)。
- [ ] "preserving the ordering" vs A0/A4 交换(§5.2)。
- [ ] 摘要/引言 "0.005–2.3%" vs JSON 最大 2.4428%(§5.3)。
- [ ] subgroup 的 cohort 计数 vs test 计数(§5.4)。
- [ ] A5 sd 0.0755 的复算(§5.5)。
- [ ] `main.tex` 第 966–968 行仍写 "seed replicates ... are in progress";与新增的 Discussion 段(1160–1171)不矛盾,但建议明确这是 **v2 重跑**,并说明 v1 pilot 不作为最终结果。
- [ ] `main.tex` 的 Limitations 建议加一句 "mIF has only four test tiles and near-zero PQ; per-stain results are reported separately"。

---

## 7. 计数口径

- **"数值格"** = 表格 data 区里承载一个数字 / 百分比 / 派生值(Δ、rank、n)的单元;行标签、mechanism 的 `\checkmark` / `--`、`\multicolumn` 的说明文字不计。
- 逐表:cohort 26;synth 18(Expected 列);cascade 8;scale 48;corrected 20;errors 15;ablation 5;interaction 5;blindspot 16;subgroup 14;efficiency 0 → **175**。
- 其中 **59 个**是实验结果类(corrected 20 + errors 15 + ablation 5 + interaction 5 + subgroup 14),**116 个**是审计 / 合成 / 仿真类。
- **`\tbd`** 只统计表格 data 区:49 个宏 / 80 个覆盖单元;另有 4 处说明性使用(§4)。

---

## 8. 复核命令(可直接跑)

在 `cellseg-plan` 下:

```python
import json
# 1) cohort 恒等式
d = json.load(open('audit/analysis_merge_accounting.json', encoding='utf-8'))
a, e, g = d['all_tiles'], d['excluding_degenerate'], d['degenerate_tiles'][0]
assert a['instances_merged'] == g['merged_by_8conn'] + e['instances_merged'] == 6448
assert a['instances_merged_by_4conn_only'] + a['instances_merged_by_diagonal_only'] == 6448
assert a['total_labels'] == 107936 and e['total_labels'] == 102436

# 2) cascade 的 tile 数
f = json.load(open('audit/falsify_designA_v3_cmp.json', encoding='utf-8'))
assert all(v['n_tiles'] == 1038 for v in f['grid'].values())

# 3) corrected Δ 与 rank
pq = {'A0':(0.2053,0.1342),'A2':(0.2819,0.1841),'A4':(0.2146,0.1266),
      'A5':(0.3294,0.2309),'A6':(0.3378,0.2352)}
assert round(pq['A6'][0]-pq['A6'][1],4) == 0.1026
print(sorted(pq, key=lambda k:-pq[k][0]))  # corrected
print(sorted(pq, key=lambda k:-pq[k][1]))  # pinned

# 4) interaction
assert round(0.3294-0.2819-0.2146+0.2053,4) == 0.0382

# 5) subgroup 加权均值
n = [33,60,30,28,4]; q = [0.3965,0.3271,0.3868,0.2864,0.0052]
print(sum(n), round(sum(ni*qi for ni,qi in zip(n,q))/sum(n),4))  # 155 0.3378
```

编译自检(片段不能单独编译):建一个与 `main.tex` 同前导的临时 harness,`\input{tables_v1.tex}`,用 TinyTeX 的 `pdflatex` 跑两遍。本次已实际编译:**7 页,无 overfull/underfull box**;只有 `sec:protocol` / `sec:res-abl` 的交叉引用和两条 `\citep` 未解析(因为片段里没有这些 section 和 `.bib`),放进 `main.tex` 后由主文件解析。

---

## 9. 变更摘要

- 新增 `tables_v1.tex`:宏 + 11 表 + 4 图注;未复用 `\pend`。
- 新增本文件 `tables_notes.md`。
- 未修改 `main.tex`、`main-zh.tex`、任何脚本 / JSON / 图片。
- 结构调整(需要作者知道):
  - `tab:corrected`:新增 A0/A2/A4/A5 行(原来只有 Ours full)、新增 B0 行、A1 行替代 "Decisive control"。
  - `tab:errors`:新增 Dice 列;行从 3 行扩成 A0–A6 + U-Net/SAM2-UNet。
  - `tab:subgroup`:从 cohort 计数改成 test 计数;H&E 拆成 10×Genomics H&E + H&E;All 行从 "group-resampled" 改成 "image-macro"(CI 仍待算)。
  - `tab:scale`:数值未改;表注补 A=4 的 2.3148% informative share。
  - 所有表注统一用 `\tabnote`,写明来源 + 种子状态。
