# 审计章节修订说明(v2)

本文件说明 `cellseg-plan/paper/audit_sections_v2.tex` 相对 `main.tex` 第 3、4 节改了什么、每个数字来自哪里、哪些地方故意留白。**只新增了 `audit_sections_v2.tex` 与本文件,未改动 `main.tex`、`main-zh.tex`、任何脚本或数据。**

---

## 0. 交付物与用法

| 项 | 内容 |
|---|---|
| 替换范围 | `main.tex` 第 269–444 行:`\section{Audit of the Ground-Truth Path}` 至 `\subsection{Statistics}` 末尾、`\section{Method: Local Joint Partitioning}` 之前 |
| 片段内容 | 第 3 节(4 个小节)+ 第 4 节(4 个小节)+ `tab:cohort` + `tab:synth` |
| 保留的 label | `sec:audit`、`sec:protocol`、`tab:cohort`、`tab:synth` |
| 新增的 label | `sec:degenerate`、`sec:threats` |
| 依赖 | 现有前导即可(`booktabs`、`amsmath`、`hyperref` 提供的 `\path`);未定义新宏 |
| 字数 | 正文约 1600 词(不含表格内容),与现稿相当 |

编译自检:在与 `main.tex` 相同前导的临时目录中 `pdflatex` 两遍,无 overfull/underfull box、无 undefined reference;`synth_cases.py` 重跑输出 `PASSED 58 / 58`。

---

## 1. 结构变化

| 位置 | 现稿 | 修订稿 |
|---|---|---|
| 3.1 | 4 条源码后果 + "label 不合并不同标签值"的范围说明 | 保留结构与内容,只压缩措辞;补 commit 短哈希 `4f7e50f` |
| 3.2 | 2 列表格;正文一段分账 + 一段截断 | 4 列表格(All / Degenerate / Remaining);正文按"语义等价 → 总账 → 机制拆分 → 截断潜伏"四段重排 |
| 3.3 | 无 | **新增 `The degenerate tile`**:单独披露坏图、判据、为何保留 |
| 3.4 | `A match at exactly IoU = 0.5` | 保留;补一句"修正版评测器保留同一 `>=` 约定",避免读者误以为我们修掉了阈值行为 |
| 4.1 | 评测器 4 点差异 + 指标定义 + merge/split 分歧 + 合成表 | 保留;把"保留 `>=`"写成明确的设计说明;合成表增加 2 行 edge-contact |
| 4.2 | Splits | 原样保留(仅措辞不变) |
| 4.3 | Statistics | 原样保留 |
| 4.4 | 无 | **新增 `Threats to validity`**:版本/入口/demo 范围、文件名推断的分组、单数据集、协议选择 |
| `tab:cohort` | 2 列,总计与分账混排 | 4 列三栏分账;坏图单列一列 |
| `tab:synth` | 16 行 | 18 行(增加 4-连通 edge contact 两行);断言数仍为 58 |

---

## 2. 改了哪些论断

> 说明:英文 `main.tex` 的 `tab:cohort` 其实**已经**有 5,465 / 983 / 622 三行分账,本次不是"从无到有",而是把分账做成表格主轴、补上 5,463 + 985 的机制拆分、并把坏图与效度威胁写成独立小节。中文 `main-zh.tex` 仍停留在旧口径(含 94.4%),不在本次修改范围。

| # | 旧稿 | 修订稿 | 依据 / 理由 |
|---|---|---|---|
| 1 | 把 "232 张 / 6,448 个" 当一个量报;中文稿表内还有 `H&E 6,087 (94.4%)` | 6,448 保留,但**紧跟着**拆成 5,465(单张坏图)+ 983(其余 231 张);94.4% **完全不出现**;H&E 只报 622/983 = 63.3% | 更正二 §1.3/§1.5。94.4% 是 6,087/6,448,由坏图驱动,不能当 cohort 结论 |
| 2 | "8-connectivity 把对角相接的实例并掉" 一般化表述 | 机制拆开:**5,463 是 4-连通就已并**(全在坏图),**985 才是 8-连通额外并**(其中 983 在其余 1,043 张) | `analysis_merge_accounting.json`;状态记录 §3.1 |
| 3 | "其余 1,043 张里 4-连通块数 = 标签数" 只作为观察 | 补上"每个实例都是 4-连通的(碎片化实例 = 0)",从而把等式严格推成"**没有两个标注对象共享一条边**",再推出"对角相接是唯一接触方式" | `instance_audit.py` 的 `frag` 定义;`instance_audit_summary.json` 的 `images_with_fragmented_instances = 0`;`excluding_degenerate.instances_merged_by_4conn_only = 0` |
| 4 | "truncation defect would alter 39 of 1,044 tiles" 可能被读成"已造成 39 张被截断" | 明确写成**潜伏缺陷**:官方入口传二值语义掩膜,demo 的 GT 与预测实测均为 0/255,所以**在审计路径上不改变任何指标**;"只有实例掩膜走同一 loader 才会发作",且发作时是"改变标签值",不是"已毁掉 39 次评测" | 状态记录 §三第 3 条;`demo/gt/*.tif` 与 `demo/output_cellpose*/*.tif` 实测唯一值 `[0,255]` |
| 5 | 语义掩膜与 `instance > 0` 的关系只在正文一句带过 | 明确写成"paired tiles 上逐像素一致、IoU = 1.0000",并说明因此可以在实例掩膜上精确重算官方路径 | `_inspect_real_masks.py` 的配对检查;状态记录 §2.3 |
| 6 | 坏图只在 3.2 末尾两句带过 | 新增 3.3:文件名、5,500 标签、中位 1 px、97.1% ≤4 px、37/35 连通块、5,465 并、5,463 已并;并说明**保留而不剔除**的理由 | `degenerate_tiles[0]`;`per_tile` 中该图记录;更正二 §1.2 与 §4 第 2 条 |
| 7 | 无 threats 小节 | 新增 4.4:结论只到"所核实的 commit / 入口 / demo";分区信息来自文件名;单数据集;协议选择 | 任务要求 + 现稿 Discussion/Limitations 的既有 scope 表述 |
| 8 | 3.4 说 pinned 实现用 `>= 0.5`,但没提修正版是否也这样 | 3.4 与 4.1 都明确:**修正版评测器保留同一 `>=` 约定**,我们修的是实例身份,不是阈值 | `corrected_eval.py` 第 260 行 `iou >= iou_threshold`;`upstream/src__eval__metrics.py` 第 725 行 |
| 9 | 合成表没有 edge-contact 行 | `tab:synth` 增加 "Edge contact" 两行(修正版 2 个目标;二值掩膜 4-/8-连通均 1 个) | `synth_cases.py` case 12a;断言总数仍 58 |

---

## 3. 数字来源(逐值)

### 3.1 权威分账:`analysis_merge_accounting.json`

路径:`cellseg-plan/audit/analysis_merge_accounting.json`。顶层键:`definition`、`all_tiles`、`excluding_degenerate`、`degenerate_tiles`、`per_stain_all`、`per_stain_excluding_degenerate`、`per_tile`(1,044 条)。

| 片段中的值 | 出现位置 | JSON 字段 / 推导 |
|---|---|---|
| 1,044 | 3.2、表 1 | `all_tiles.tiles`;也等于 `len(per_tile)` |
| 107,936 | 3.2、表 1 | `all_tiles.total_labels` |
| 232 | 3.2、表 1 | `all_tiles.tiles_affected` |
| 22.22% | 表 1 | `all_tiles.tiles_affected_pct` |
| 22.2% | 3.2 正文 | 22.22 四舍五入到一位 |
| 6,448 | 3.2、表 1 | `all_tiles.instances_merged` |
| 5,465 | 3.2、3.3、表 1 | `degenerate_tiles[0].merged_by_8conn` |
| 5,500 | 3.2、3.3、表 1 | `degenerate_tiles[0].n_labels` |
| 1 px(中位面积) | 3.3 | `degenerate_tiles[0].median_label_px = 1.0` |
| 97.1% | 3.3 | `degenerate_tiles[0].small_label_fraction = 0.9715`(JSON 四位小数;对应更正二 §1.2 的 `5,343 / 5,500 = 97.145%`)→ 97.1% |
| 37 | 3.3、表 1 的分账背景 | `degenerate_tiles[0].cc4` |
| 35 | 3.3 | `degenerate_tiles[0].cc8` |
| 5,463 | 3.2、3.3、表 1 | `per_tile` 中该图 `merged_by_4conn = 5,463`;也等于 `5,500 − 37`;总量 `all_tiles.instances_merged_by_4conn_only = 5,463` |
| 2(坏图的对角仅并) | 表 1 | `per_tile` 中该图 `diag_only = 2`;也等于 `37 − 35` |
| 1,043 | 3.2、表 1 | `excluding_degenerate.tiles` |
| 102,436 | 表 1 | `excluding_degenerate.total_labels`;也等于 `107,936 − 5,500` |
| 231 | 3.2、表 1 | `excluding_degenerate.tiles_affected` |
| 22.15% | 表 1 | `excluding_degenerate.tiles_affected_pct` |
| 983 | 3.2、3.3、表 1 | `excluding_degenerate.instances_merged`;也等于 `985 − 2` |
| 2(每受影响图中位) | 3.2、表 1 | `all_tiles.merged_per_affected_tile_median = 2.0`;`excluding_degenerate.merged_per_affected_tile_median = 2.0` |
| 141 | 3.2、表 1 | `excluding_degenerate.merged_per_affected_tile_max` |
| 5,465(全库最大) | 表 1 | `all_tiles.merged_per_affected_tile_max` |
| 5,463(4-连通已并,全在坏图) | 3.2、表 1 | `excluding_degenerate.instances_merged_by_4conn_only = 0`,故 5,463 全来自坏图 |
| 985(仅对角) | 3.2、表 1 | `all_tiles.instances_merged_by_diagonal_only` |
| 983(其余图仅对角) | 3.2、表 1 | `excluding_degenerate.instances_merged_by_diagonal_only` |
| 0(其余图 4-连通已并) | 表 1 | `excluding_degenerate.instances_merged_by_4conn_only` |
| 6,087(全库 H&E 被并) | 表 1 | `per_stain_all.HE.instances_merged` |
| 622(其余 H&E 被并) | 3.2、表 1 | `per_stain_excluding_degenerate.HE.instances_merged` |
| 63.3% | 3.2、表 1 | `622 / 983 = 63.28%` → 63.3% |

**恒等式核对(均已在 JSON 上复算):**

- `5,465 + 983 = 6,448`
- `5,463 + 985 = 6,448`
- `5,500 − 35 = 5,465`;`5,500 − 37 = 5,463`
- `985 − 2 = 983`
- `107,936 − 5,500 = 102,436`
- `5,465 + 622 = 6,087`
- `232 = 231 + 1`;`1,044 = 1,043 + 1`
- 逐图求和:`sum(per_tile[i].merged_by_8conn) = 6,448`;`sum(per_tile[i].diag_only) = 985`;`sum(per_tile[i].merged_by_4conn) = 5,463`

**判据原文(3.3 的 `≤4 px / >50%`):**

- `definition.degenerate_tile = "median label area <= 4 px or > 50% of labels <= 4 px"`
- 脚本常量:`SMALL_PX = 4`、`SMALL_FRAC = 0.5`(`analysis_merge_accounting.py`)

**全库只命中 1 张:** `degenerate_tiles` 数组长度为 1;`per_tile` 中 `degenerate == True` 的记录数为 1。

### 3.2 队列属性:`instance_audit_summary.json`

路径:`cellseg-plan/audit/instance_audit_summary.json`。

| 片段中的值 | 出现位置 | 字段 |
|---|---|---|
| 39 张含 >255 标签 | 3.2 | `images_with_label_gt255 = 39` |
| 最大标签 5,501 | 3.2 | `max_label_observed = 5501` |
| 全部 `uint16` | 3.2 | `dtypes = {"uint16": 1044}` |
| 非零标签最小值 2 | 3.2 | `label_min_values = {"2": 1044}` |
| 每图 14–5,500 个标签 | 3.2 | `labels_per_image.min = 14`、`max = 5500` |
| 88 个来源分组 | 4.2 | `n_source_groups = 88` |

> 注:39 / 5,501 在 `analysis_merge_accounting.json` 中**没有对应的汇总字段**;它来自 `instance_audit_summary.json`,由 `instance_audit.py` 产出。原 `main.tex` 表 1 用的也是这两个字段。

### 3.3 来源分组规模:`instance_audit.csv`

| 片段中的值 | 出现位置 | 来源 / 推导 |
|---|---|---|
| 108(最大分组覆盖图数) | 4.2 | `instance_audit.csv` 的 `source_group` 列;按行计数得 88 组,最大组 `HH799999864GO_W8` = 108 行 |

> 88 同时有 JSON 的 `n_source_groups` 字段;108 只从 CSV 计数得到,JSON 未存最大组规模。已在本地复算:`Counter(source_group).most_common(1)[0] == ('HH799999864GO_W8', 108)`,且组数为 88。

### 3.4 脚本 / 非 JSON 来源

| 片段中的值 / 事实 | 出现位置 | 来源 |
|---|---|---|
| IoU = 1.0000(语义 vs `instance>0`) | 3.2 | `_inspect_real_masks.py` 的 "PAIRED semantic vs instance consistency" 打印;状态记录 §2.3。**不是 JSON 字段**;范围仅"配对的 tile" |
| demo GT 与预测为 0/255 | 3.2 | 直接读取 `audit/demo/gt/*.tif`(6 个)与 `audit/demo/output_cellpose*/`(3 个),`np.unique` 均为 `[0,255]` |
| IoU 恰好 0.50 被判匹配 | 3.4 | `synth_cases.py` case 9b(72/144 = 0.50,`tp = 1`);`upstream/src__eval__metrics.py` 第 725 行 `iou_value >= iou_threshold` |
| 修正版也保留 `>=` | 3.4、4.1 | `corrected_eval.py` 第 260 行 `iou >= iou_threshold`;docstring 明确写 "following the standard PQ convention" |
| 原始 PQ 定义用严格大于 | 3.4 | 状态记录 §3.2(由 gpt-6 指出并接受);本次按任务要求原样写入,未自行加引文 |
| 58 条断言全部通过 | 4.1、表 2 | `synth_cases.py` 运行输出 `PASSED 58 / 58`(本次重跑确认) |
| commit `4f7e50f` | 3.1、4.4 | `corrected_eval.py` docstring 的 pinned commit;状态记录 §三 |
| `LabelDtypeError`、`None`、联合直方图、`O(pixels)`、merge/split 显式规则 | 4.1 | `corrected_eval.py` 的 `__all__`、`pixel_stats`、`_iou_matrix`、`object_stats` 与 docstring |
| 源码四行:`uint8` 缓冲、`key=0`、`label(..., connectivity=2)`、GT 路径 `img→mask` | 3.1 | `upstream/src__eval__cell_eval_multi.py` 第 133–140、164–173 行 |

### 3.5 更正说明:`更正2-合并实例数与尺度口径.md`

- "6,448 被一张坏标注绑架"、"5,465 来自同一张图"、"剔除后 983 / 231、中位 2、最大 141"、"HE 622(63.3%)"、"6,448 = 5,463 + 985"、"其余 1,043 张 4-连通块数 = 标签数"、"97.1% ≤4 px" — 均取自该文件 §1.2–§1.5。
- 该文件 §4 第 2 条明确建议"坏图正文披露 + 不做剔除",3.3 的保留理由与此一致。
- 该文件 §1.2 的"前景总像素 17,450"**未使用**(不是本次论证必需,避免堆数字)。
- 中文稿里的 94.4% 本次**不采用**;英文稿 `main.tex` 表 1 本来也已没有 94.4%,只有中文稿 `main-zh.tex` 还有,需另行处理(不在本次改动范围)。

---

## 4. 两张表

### `tab:cohort`

- 由 2 列改为 4 列:`Quantity | All tiles | Degenerate | Remaining`。
- 三栏分账严格对应任务要求:总计 1,044 / 坏图 1 / 其余 1,043。
- 行:
  1. Tiles audited
  2. Instance labels
  3. Tiles affected by 8-connectivity
  4. Instance identities merged
  5. 其中 4-连通已并
  6. 其中仅对角并
  7. 每受影响图中位
  8. 每受影响图最大
  9. H&E 中被并数
- `--` 只用于"单张图没有中位数"这一格,不是缺失数据;caption 已注明。
- 没有把 39 张 >255 放进表:该属性**没有按坏图/其余分账**(见 §5);若放进 All / Degenerate / Remaining 三栏,会诱导读者把 `39` 当成"其余 0"或"坏图 0"。截断事实放在 3.2 正文,只报 cohort 总数。
- 删掉的原表行及去向:
  - `Label dtype`、`Minimum nonzero label`:移入 3.2 正文(仍写 `uint16`、最小值 2)。
  - `Instances per tile (min/median/max)`:移入 3.2 正文的"14–5,500";中位数 78 未写(论证不需要)。
  - `Tiles with fragmented instances`:改写成 3.2 的"every instance is 4-connected"(碎片化 = 0),并用它支撑"无共享边"的推理。
  - `Foreground fraction`、`Source groups`:前者删除(论证不需要);后者移到 4.2(88 组)。
- caption 明确"All values are measured",与正文一致。

### `tab:synth`

- 原 16 行保留,新增:
  - `Edge contact & corrected evaluator objects & 2`
  - `Edge contact & objects on binary mask, 4- and 8-connectivity & 1`
- 这两行对应 `synth_cases.py` case 12a(以及 case 15 的 edge-touching 行),用来支撑 3.2 的"4-连通就会并共享边的实例"。
- 断言总数仍是 **58**:表的行是"case",不是断言数;一个 case 可含多个 `check()`。`58` 来自运行输出,不是表格行数。
- 表 2 的所有 Expected 值(`300`、`<300`、`2`、`1`、`0.0`、`1.0`、`3`、`0.50`、`undefined`、`LabelDtypeError`)是 `synth_cases.py` 中 `check(name, got, want)` 的 `want` 参数,是**期望行为**,不是实验结果。
- 3.1 的 `256` 是 `uint8` 取模运算的基数(类型语义),不是测量值;`0`/`255` 是 demo 文件实测唯一值。

---

## 5. 故意不写死 / 等实验补齐

| # | 没有写的内容 | 为什么不写 | 若补齐,需要什么 |
|---|---|---|---|
| 1 | "某篇已发表结果因此是错的" | 需要 version → entry point → prediction files → result table 的可追踪链,本项目没有 | 官方各方法的预测文件 + 其实际调用的入口/commit |
| 2 | 修正协议对 leaderboard 的具体分数影响 | 没有在 published predictions 上重跑 | 各方法预测 + 修正版评测器全量重跑 |
| 3 | 39 张 >255 在"坏图 / 其余"上的分账 | 本次只取 cohort 总数;逐图最大标签未单独汇总进 `analysis_merge_accounting.json` | 从 1,044 个实例掩膜逐图取 `label_max`,按 degenerate 标记分组 |
| 4 | "39 张图被截断 / 39 次评测被毁" | 事实是**潜伏**:官方入口传二值语义掩膜,在审计路径上不改指标 | 只有把实例掩膜送进同一 loader 才会发作;需要那样的运行才能报影响 |
| 5 | 坏图的 provenance / 原本想标什么 | 只能确认它不满足实例标注判据,不能替作者解释意图 | 原始标注工具、导出脚本或作者说明 |
| 6 | "全部 1,044 张的语义掩膜都等于 `instance>0`" | 只在 paired tiles 上实测;不能外推到全部 | 下载全部 `-mask.tif` 并逐图比对(或作者保证一致性) |
| 7 | "所有方法的预测都是二值" | 只直接核对了 released demo 里的 3 个预测文件 | 各方法在完整 cohort 上的输出 |
| 8 | IoU 阈值敏感性(0.5 vs 0.5+ε)的具体数值 | 审计只指出边界性质,没有做 sweep | 在修正版评测器上跑阈值 sweep |
| 9 | 外部数据集验证 / 细胞核特异结论 | 单数据集;xlsx 没有 per-image 的 cell/nucleus 字段 | 第二个数据集 + 逐图标注类型 |
| 10 | "已逐图人工判定 1,044 张都是实例标注" | 只做了数据驱动的自动判据,没有逐图目检 | 人工复核(至少复核被 flag 的与边界样本) |

这些留白在正文里都用**范围限定**表达(如 "for paired tiles"、"on the released demo we inspected"、"would fire only if"),没有用假数字填。

---

## 6. `\pend` 说明

- **本片段没有使用 `\pend`,一个都没有。**
- 原因:第 3、4 节没有"等训练跑完再填"的表格单元;所有进入表格与正文的数字都是实测值或由实测字段直接推导。`\pend` 的定义是红色 `0.00`,不是"未测"标记;放进 `tab:cohort` 会与 caption 的 "All values are measured" 直接冲突,也会让读者以为测到了 0.00。
- 真正待补的量(leaderboard 影响、阈值 sweep 等)已在 §5 用文字明确标为未测;若父代理坚持要机械占位,建议**新增**一个 `\tbd` 宏(如红色 `[TBD]`),只放在确实待跑的句子/表格里,不要复用 `\pend`。

---

## 7. 与 `main.tex` 其余部分的一致性 / 需要父代理决断

1. **数字一致**:Abstract、Introduction contribution (1)、Conclusion 都已写 232 / 22.2% / 6,448 / 5,465 / 983 / 39 / 58;本片段与之一致。
2. **Abstract 的 "every method's prediction are binary" 比本片段宽**:本片段只声称 "released demo we inspected" 的 GT 和预测是 0/255。建议父代理统一措辞(我不能改 `main.tex`)。
3. **Conclusion 的 "8-connectivity collapses 6,448 ... 983 once a single degenerate annotation is set aside"** 与本片段一致;但 conclusion 仍以 6,448 开头,而本片段明确说 6,448 不是 cohort-level 数字。若审稿人追问,建议 conclusion 也改成"6,448(其中 5,465 来自单张坏图;其余 983)"或直接以 983 为主。此事需父代理决定。
4. **Limitations 已有一句** "One tile contains 5,500 labels inside 37 connected components..."。本片段 3.3 展开同一事实;两处可并存(一处披露、一处限制),但若嫌重复,可删 Limitations 那句。
5. **`main-zh.tex` 未改**:其 `tab:cohort` 仍有 `H&E 6,087 (94.4%)`,与更正二冲突;需要单独修订中文稿。
6. **label 无悬空**:`sec:protocol` 仍被 Experiments 引用(第 790 行);`tab:cohort` / `tab:synth` 只在第 3/4 节引用;替换后无重复 label。
7. **`\path` 依赖**:`main.tex` 已加载 `hyperref`,因此 `\path{...}` 可用;若目标期刊模板移除 hyperref,把 `\path` 换回 `\texttt{...}` 并手动加 `\allowbreak` 即可(注意 `\allowbreak` 后不要换行,否则空格被吞掉、断点失效)。

---

## 8. 最短复核路径

```powershell
# 1) 合成断言仍为 58/58
C:\Python314\python.exe cellseg-plan\audit\synth_cases.py

# 2) 分账恒等式(在 audit 目录下)
C:\Python314\python.exe -c "import json; d=json.load(open('analysis_merge_accounting.json',encoding='utf-8')); a=d['all_tiles']; e=d['excluding_degenerate']; g=d['degenerate_tiles'][0]; print(a['instances_merged'], g['merged_by_8conn']+e['instances_merged'], a['instances_merged_by_4conn_only']+a['instances_merged_by_diagonal_only'])"
```

编译片段无法单独 `pdflatex`,因为它是**不含 `\documentclass` 的正文片段**。本次做法:在临时目录建一个与 `main.tex` 相同前导的 `test.tex`,内容为前导 + `\begin{document}\input{audit_sections_v2.tex}\end{document}`,编译两遍;无 overfull/underfull box、无 undefined reference。

已实际执行:1) 输出 `PASSED 58 / 58`;2) 三个数均为 `6448`;3) 临时 harness 两遍编译通过。
