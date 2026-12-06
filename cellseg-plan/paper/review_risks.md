# 红队审查报告：`main.tex`（MIA / PLOS Computational Biology 档次）

**审查人角色**：苛刻但公正的 SCI 审稿人（医学图像分析 / 计算生物学方向）。
**审查对象**：`cellseg-plan/paper/main.tex`（2026-11-07 11:32:33 版，1,250 行；对应 PDF 11:32:38，17 页）、`refs.bib`、`refs_related_work.bib`、`experiments/结果-第一轮.md`。
**核对范围**：稿件正文声明的每个关键数字，我都回到它命名的脚本/JSON/CSV 核对（`instance_audit_summary.json`、`analysis_merge_accounting.json`、`analysis_scale_for_gfb.json`、`analysis_window_agreement.json`、`analysis_graph_structure.json`、`analysis_triangle_blindspot.json`、`falsify_designA_v3_cmp.json`、`synth_cases.py`、`corrected_eval.py`、上游 `cell_eval_multi.py` / `metrics.py`）。另外核对了 CellBinDB 原文（GigaScience 2025, giaf069）的评测协议与 Hirling 2024 的摘要。
**纪律**：除本文件外未修改任何文件。所有行号均指上述 1,250 行版本；若稿件继续变动，请以小节名 + 原文引语定位。

---

## 一、一句话判决

**Reject（建议重投），不是 major revision。**

理由不是"实验还不够多"，而是：**这版稿子在同一个 PDF 里同时说"我们不再主张增益、主矩阵正在重跑"和"benchmark 低估了大约四分之一、A6 最好"**；中心比较表 `tab:corrected` 有 18 个红色 `0.00`，全文共 60 个占位；方法侧的决定性对照 A1（motif pruning）标着 "not run"；架构图标着"full encoder fine-tuning"而实验冻结编码器；唯一的多结果臂 A5 在作者自己的实验记录里有一个种子崩到 PQ 0.149，正文没有报。把这四条中的任何一条单独交给审稿人，都足以 reject；放在一起，编辑很可能直接 desk reject。

公平地说，**审计侧是真发现，而且披露得比多数论文诚实**（见下一节）。如果把它拆成一篇"审计 + 修正评测器 + 源代码级复核"的完整论文，补上 `tab:corrected` 的多方法结果与排名变化、加一个阈值扫描、把代码/数据 DOI 写清楚，PLOS Computational Biology 的 major revision 是够得着的。**当前"审计 + 半成品模块"的混合体，是两条路里最差的组合。**

---

## 二、先说我认为站得住的部分

1. **源码级审计是具体的、可复核的**：`uint8` 缓冲、`key=0`、`connectivity=2`、`-mask.tif` 路径、`-instancemask.tif` 从未被引用——这些都能在上游 `cell_eval_multi.py` 里逐行对上（L133-140、L172-173）。这不是"猜测实现行为"。
2. **对坏图的披露是加分项**：摘要 L61-64 明说 5,465/6,448 来自一张非实例标注的文件，并说 "We report both figures rather than the aggregate"；§3.3 L469-476 解释为什么保留而不是删除。这比很多"把异常值删掉让图好看"的稿子诚实。
3. **尺度测量（`tab:scale`）与 15 类分区枚举（12/15 出现）是有价值的负结果**：A=1 的 0.0050%、A=32 的 81.49%、以及"三种只合并对角线的类在 GT 中出现 0 次"都可复核（`analysis_scale_for_gfb.json`、`analysis_partition_occurrence.json`）。
4. **对局部性、全局一致性、上界的限定写在正文里**（Related Work L256-258、Limitations L1209-1213），没有藏在补充材料。
5. **引用核查总体扎实**：我核了 Hirling 2024 的摘要，它确实说 "these misinterpretations can alter leaderboards"；CellBinDB 原文也确实报 PQ（含公式），并写 "greater than 0.5"。这两条都能支撑稿件的核心前提——但稿件没有把第二句用起来（见风险 10）。

这些优点决定了"审计主线值得救"；下面的风险决定了"这一版不能投"。

---

## 三、Top 10 拒稿风险

### 风险 1（致命）：稿子自认主实验"正在重跑"，结果段却还在报旧结论——全文没有统一论点

**风险出处**
- 摘要 L89-93："In our first runs the margin over the baseline did not survive seed variation ... **The matrix is being re-run under a stabilised schedule, and we claim no gain until the ordering reproduces there.**"
- Intro L184-187："**We therefore present no gain.**"
- Discussion L1160-1171："**Seed variation removed our own conclusion** ... we therefore claim no gain."
- Discussion L1140-1145："**We do not report the size of that effect**: it comes from runs that proved seed-sensitive, and it is being re-measured."
- **但** §4.2 L958-968 仍然报："the pinned path compresses the A2−A0 gap from 0.0766 to 0.0499 (−35%) and the A5−A0 gap from 0.1241 to 0.0967 (−22%) ... **On this evidence the benchmark understates by roughly a quarter** the benefit that better instance separation produces."
- **但** `tab:ablation` L1015 仍把 A6=0.3378 加粗；`tab:interaction` L1034-1035 仍用这组单种子值算 +0.0382。

**审稿人会怎么问**
> "Your abstract says the matrix is being re-run and you claim no gain, yet your Results reports −35% and −22% and calls the benchmark's understatement 'roughly a quarter'; which manuscript am I reviewing?"

**可执行修法**
二选一，不能保留半改状态。
- **(a) 审计主线（推荐）**：删掉 §4.2 的 −35%/−22% 与 "roughly a quarter" 整段；删掉 `tab:interaction`；把 `tab:ablation` 的 A5/A6 移到明确标注 "preliminary, single-seed, not interpretable" 的附表，或整表删除；Results 只报审计（这是已完成的）与 `tab:scale` 的边界分析。这样全文与"we claim no gain"自洽。
- **(b) 方法主线**：撤回 "no gain / being re-run" 的表述，补 ≥3 种子 + group-level CI 后，再把这组数字作为结果报出来；在此之前不要在 §4.2 用它们下任何结论。

**严重度：致命。** 这不是措辞问题，是"论文到底主张什么"的问题；审稿人只要把摘要和 §4.2 并排读，就会认定作者没有收敛。

---

### 风险 2（致命）：中心比较表是空的，决定性基线 A1 没跑

**风险出处**
- `tab:corrected` L936-956：6 个方法 × 3 列 `\pend` = **18 个红 0.00**（L947-952）；只有 "Ours (full)" 一行有数（0.2352 / 0.3378）。
- `tab:errors` L972-988：**15 个**；`tab:subgroup` L1078-1096：**15 个**；`tab:efficiency` L1100-1115：**12 个**。合计 **60 个**占位（我逐行数的；`投稿方案.md` 里的 79 是旧版）。
- A1 `motif pruning` L1011 "not run"；A7 `dense model, matched parameter budget` L1016 "not run"。而 §6.4 L996-997 自己说 "A1 is the decisive comparison"；D3 L1193-1194 也挂在 A1 上。
- 文件头 L10-12 自己写："**No placeholder may survive into a submitted PDF.**"

**审稿人会怎么问**
> "Your central table has one row of numbers and eighteen red zeros, your decisive baseline is 'not run', and your abstract says the main matrix is still being re-run; why is this submitted as a paper rather than a progress report?"

**可执行修法**
- 投稿前把 60 个 `\pend` 全部换成实测值；至少补 SAM2-UNet、Cellpose3/4、cellSAM、U-Net 在**同一 test split、同一后处理**下的两条路径结果，并给出 "Rank change" 列的真实值。
- 跑 A1：A0 的预测图 → motif pruning → 重出实例 → 评测；同时报"删掉多少假边 / 误删多少真边"。
- 跑 A7：同参数预算的 dense 对照，否则无法把增益归因于机制而不是容量。
- 加 Data/Code Availability：仓库 URL、Zenodo DOI（数据侧已有 `10.5281/zenodo.14312044`）、split 文件与 SHA-256、精确命令。
- 如果这些在投稿前做不完，**不要投**；这是 desk reject 的最短路径。

**严重度：致命。**

---

### 风险 3（致命）：单种子、A5 崩盘、以及"不稳定属于训练协议"的无证据归因

**风险出处**
- §4.2 L966-968 承认 "These are single-seed, 20-epoch runs; seed replicates and the baseline rows are in progress"；§4.3 L572-573 说 "Seed variation is reported separately"，但全文没有任何种子方差表。
- `experiments/结果-第一轮.md` L57-73 的三种子表：A5 = **0.3294 / 0.1490 / 0.2806**（mean 0.2530 ± 0.0755）；A0 = 0.2053 / 0.2198 / 0.2484（mean 0.2245 ± 0.0220）；文件自己写 "**第一轮'A5 比 A0 高 0.12'的结论作废**"。
- 稿件报的 A5=0.3294 是三个种子的**最大值**，A0=0.2053 是**最小值**；单种子 A5−A0=0.1241 是三组配对里最大的。A5 的 sd 是 A0 的 **3.4 倍**。
- 新版摘要 L90-92 与 Discussion L1163-1165 说 "a baseline without it degraded as well, so **the instability belongs to the training protocol**"。但三种子表里 A0 并没有崩到 0.149 这种程度；稿件没有给出"基线也崩"的那个种子的数字。

**审稿人会怎么问**
> "Your own log shows A5 at PQ 0.149 on one seed and an sd 3.4× the baseline's; where is the baseline's failing seed that justifies attributing the instability to the training protocol rather than to the feedback loop?"

**可执行修法**
- 正文/补充原样报出三种子表：每个臂的 mean ± sd、按 seed 配对的差、group-level CI；明确写 A5 的 0.1490 与"约 1/3 种子退化"。
- 如果基线（B0/A0）确实也有崩盘的种子，给出逐种子值；否则删掉"属于训练协议"的因果归因——现在这句话是在替模块找台阶，审稿人不会接受。
- 把 D1 的 CI 真算出来；如果 A6−A5=0.0084 落在 CI 内，就不要在 `tab:ablation` 里加粗 A6。
- 想救模块的话，先测 `结果-第一轮.md` L75-79 提出的零初始化修正（`feat2 = feat` at step 0）并重跑种子；这是唯一有机会把"负结果"翻成"稳定性修复"的实验。

**严重度：致命。** 选择性报告 + 无证据归因，是审稿人最不能原谅的两件事。

---

### 风险 4（致命，诚信）：架构图与 §5.5 把"全量微调"算作本文贡献，但实验冻结编码器

**风险出处**
- `fig:arch` 图注 L778："Green marks this work: **full encoder fine-tuning**, the Group-Feedback Block, and the boundary head."
- §5.5 L766-769："the upstream default freezes only the original encoder ... **our full fine-tuning therefore changes the encoder**, not the rest. The figure marks that encoder."
- 但 §6.1 L921-923："The backbone is the SAM2 Hiera-L encoder, **frozen as in the reference implementation**, with adapters, the receptive-field blocks, the decoder, GFB and the heads trainable (**4.5M of 216.5M parameters**)."
- `结果-第一轮.md` L52："**未做全量微调**。所有组都冻结编码器；论文把'全量微调'列为贡献之一，需单独一组对照。"

**审稿人会怎么问**
> "Your figure marks full encoder fine-tuning as your contribution, but you train 4.5M of 216.5M parameters with the encoder frozen — which is the paper's method?"

**可执行修法**
- 默认方案（成本最低、最诚实）：删掉 `fig:arch` 里的 "full encoder fine-tuning"、改图注、改 §5.5，把编码器改画成 "frozen (as reference)"，并在 §6.1 明说"全程 4.5M 可训练"。
- 如果确实要保留这条贡献：补一组全量微调对照（同 split、同种子、同 epoch），并承担显存/学习率的重跑成本；4.5M/216.5M 与 "full fine-tuning" 不能同时出现在一篇稿子里。

**严重度：致命（诚信）。** 这是审稿人五分钟内就能核对的矛盾，一旦发现，整篇的可信度都会被连带质疑。

---

### 风险 5（致命）："removed none of 1,575" 与 `tab:blindspot` 相反；结构规则模拟没有正边

**风险出处**
- Intro L181-182："a parameter-free structural rule **removed none of 1,575** injected wrong links at a 1% error rate, so it is silent..."
- §4.5 L1048-1049："when we injected false links at a 1% rate the rule **removed 0 of 1,575** wrong links — it is completely silent..."
- Discussion L1153-1155："The parameter-free structural rule ... **removed none of 1,575** injected wrong links at a 1% error rate..."
- **但** `tab:blindspot` L1069-1070："Survive pruning **0** / 54 / 443 / 2,640"；"Survive (%) **0.00** / 1.17 / 5.02 / 15.11"。**0 survive = 1,575 全被删**，不是"一条没删"。三处正文与表相反。
- 更根本：`analysis_triangle_blindspot.py` L35-57 与 `falsify_designA_v3_cmp.py` L6-11 把节点设为 **GT 实例**，每条边都是两个**不同实例**的接触；脚本自己写 "Every such pair is CORRECTLY a SEPARATE decision, so any edge we add is a false positive." 三角支持只在**注入的假边子图**内计算（L91-92），不是在完整预测图上算；真实的模型假边率从未测量，"1%" 是假设。

**审稿人会怎么问**
> "Your table says zero wrong links survive at 1% — i.e. all 1,575 were removed — while three passages say the rule removed none; and since your graph contains only false edges, how does this measure the rule on a real prediction graph?"

**可执行修法**
- 先把三处文字改成与表一致。如果正确读法是"低密度下规则把边全删了"，就照实写，并删掉 "silent" 这个词。
- 在**完整图**上算三角支持（包括真边），而不是只在注入子图上算。
- 测出**预测图**的真实假边率（validation 上 predicted graph vs GT），不要用假设的 1%。
- 跑 A1（真实预测图上的 motif pruning），同时报"删掉多少假边 / 误删多少真边"；如果规则在低密度下把真边也删了，那它的问题不是"沉默"而是"破坏性"。
- 这样改完，负结果的论证会更强：不是"结构规则没用"，而是"结构规则无法区分，且其代价未被测量"。

**严重度：致命。** 这是负结果的核心证据，三处正文与表相反，审稿人不会继续读。

---

### 风险 6（严重）：没有基线，没有排名变化；审计的"后果"没有被证明

**风险出处**
- `tab:corrected` L947-952 的基线行全是 `\pend`；L953 只有本文模型。
- §4.2 L963："while **preserving the ordering in this run**"；"Rank change" 列（L945、L947-953）全是 "--"。
- Discussion L1140-1145 说压缩"可能重排"，但 "needs the group-level confidence intervals the protocol is designed to supply"——这些 CI 没有。
- 唯一测到的后果是本文自己模型的 +0.1026 偏移，排序未变。审计最有力的可能结果——"这个 bug 会改变方法排序"——没有被测。

**审稿人会怎么问**
> "So the defect changes absolute scores but not the ranking, and only for your own 20-epoch model; why should the community care, and how do you know the compression generalizes?"

**可执行修法**
- 至少跑 SAM2-UNet、Cellpose3/4、cellSAM、U-Net 的同 split 预测，两条路径都评，报排名变化与 group-level CI。
- 如果排序确实不变，就明确改写为"绝对分数不可比 / 报告口径错误"，**不要**说"排行榜会变"；把贡献定位成"报告层面的错误"，而不是"结论层面的错误"。
- 加阈值扫描（0.2/0.4/0.5/0.55/0.6/0.8），看排序是否在别的阈值下翻转；这比单一 0.5 的轶事有力得多。

**严重度：严重。** 审计本身可以成立，但"so what"目前是空的。

---

### 风险 7（严重）：修正评测器没有证明与官方等价；Δ 混淆了 GT、预测和实现

**风险出处**
- §4.1 L508-514："**Metric definitions are matched to the original**: ... SQ, RQ and PQ use an IoU threshold of 0.5 ..."
- 但修正评测器用 Hungarian 赋值算 TP（`corrected_eval.py` L250-262）；官方 `compute_pq` 是在图修正后的 `_correct` 检测上数 TP（`metrics.py` L719-727）；RQ 分母是 `tp+0.5(fp+fn)`（`corrected_eval.py` L273），官方是 `tp+0.5(gained+missed)`（`metrics.py` L732）；merge/split 规则不同（已披露 L516-521）。
- CellBinDB 原文的协议又是 "closest ground-truth object" + "greater than 0.5"——第三种匹配规则。
- 官方路径对**预测**也做二值化 + 8-连通重推导（`cell_eval_multi.py` L172-173），修正路径保留预测标签；所以 +0.1026 不是"GT 变粗"一项，而是 GT 与预测两侧同时变。
- `tab:synth`（L524-554）没有"在二值输入上与官方实现一致"的断言。

**审稿人会怎么问**
> "Have you shown that your evaluator reproduces the pinned one on binary inputs where the two should agree? If not, how much of the 0.1026 is your matching rule rather than the label path?"

**可执行修法**
- 加一个**二值输入上的等价性测试**：同一 GT/预测，两个实现，报 Δ；如果不等价，先解释清楚再谈审计。
- 做 2×2 分解：GT 二值/实例 × 预测二值/实例，四项都报，才能把 +0.1026 拆成"GT 侧 / 预测侧 / 实现侧"。
- 明说两侧都变；要么实现 CellBinDB 文档的 matching rule，要么论证 Hungarian 的合理性。
- 把 `corrected_eval.py` 里 ">= ... following the standard PQ convention" 的 docstring 与正文 "strict inequality" 对齐——现在代码注释和论文正文互相打脸。

**严重度：严重。** 这是中心测量的效度问题；不解决，+0.1026 的解释就不成立。

---

### 风险 8（严重）："闭环 / 架构层创新"站不住；缺 CRF-as-RNN / feedback 一线

**风险出处**
- §1 L195-205："**The one change we make to information flow** ... the network predicts a grouping, that prediction is used to re-average its own features, and the prediction is repeated..."
- Figure `fig:loop` L210-218："**a closed loop** ... the network's own output reshapes the representation on which its next prediction is made."
- §5.4 L692-716：两遍；§5.8 L872-877："**side-attached** ... the semantic head continues to read that feature directly, so the main forward path is unchanged."
- Related Work 没有 CRF-as-RNN（Zheng et al., ICCV 2015）、Feedback Networks（Zamir et al., CVPR 2017）、iterative mask refinement 这一线。

**审稿人会怎么问**
> "How is 'the prediction re-averages its own features and the prediction is repeated' different from mean-field CRF inference as an RNN, and why is a two-pass side branch that leaves the semantic head untouched an architectural innovation?"

**可执行修法**
- 补并区分 CRF-as-RNN、feedback/refinement networks、mask-guided feature aggregation、iterative mask refinement。
- 要么删掉 "closed loop / architectural innovation"，要么把它精确写成"两遍的、侧挂的分区/边界精化"；明说主语义 logits 是否改变。如果不改变，就不要用 "architecture" 这个词。
- 如果保留"闭环"，就要给出"第二遍相对第一遍改了多少错误"的测量；现在只有机制叙事，没有这个数。

**严重度：严重。** 作为工程模块它是合理的；作为"架构层创新"它站不住。这是全文最容易被一句话打穿的地方。

---

### 风险 9（严重）：6,448 与 `tab:cascade` 的 5,130 都被同一张坏图驱动

**风险出处**
- 摘要 L58-64、Intro L142-146、Conclusion L1227-1235 仍以 **6,448** 开头；5,465 来自那张坏图；干净口径是 983（102,436 个标签的 **0.96%**，中位 2）。
- 更少人注意到：`tab:cascade`（§5.1 L623-630、L644-645）的 worst tile 在 5%/10%/20% 是 1,938 / 3,615 / 5,130；而**第二大的 tile 只有 768 个标签**（`instance_audit.csv`），所以这些 worst case 在数学上必然是那张 5,500 标签的坏图；mean 14.10 也被它拉高。
- 新版 Discussion L1173-1182 的 "report aggregate + partition" 是好的防御，但没有回答"5,130 是不是同一张图"。

**审稿人会怎么问**
> "Eighty-five percent of your headline and all your worst-case percolation numbers come from the same file you say is not an instance annotation; what survives when it is excluded?"

**可执行修法**
- 以 **983** 为首要数字（摘要第一句就写 983；6,448 放括号/脚注，标 "raw archive, dominated by one file"）。
- 重跑 `tab:cascade` **排除坏图**，报干净 cohort 的 mean/median/worst；如果 percolation 结论只在坏图上成立，就删掉"非线性质"的强表述。
- 在 §5.1 明确写 "5,130 is the degenerate tile"；在表注里写 "all 1,044 tiles, including the degenerate file"。
- 39 张 >255 的 exposure 与 observed corruption 已经分开了，保留这个处理。

**严重度：严重。** 披露是有的，但两个 headline 都被同一张图绑架，审稿人会认为"审计的规模被夸大了"。

---

### 风险 10（严重）：精确 0.5 的对半切是测度零事件；修正评测器保留 `>=`；阈值敏感性没做

**风险出处**
- §3.4 L478-489；`tab:synth` L548；§4.1 L508-514；Threats L609 自己说 "**threshold sensitivity is not established**".
- 对半切 IoU=0.50 只在"精确等分"时发生；任何不等分都有一半 >0.5、一半 <0.5，所以 `>=` 与 `>` 只在恰好 0.5 时不同。
- 修正评测器保留 `>=`（L511-514），所以它**不修**这个问题。
- CellBinDB 原文写的是 "**greater than 0.5**"；官方代码支持 `--multi_threshold` [0.2,0.4,0.5,0.55,0.6,0.8]（`cell_eval_multi.py` L212-216），但论文没跑。

**审稿人会怎么问**
> "An exact 50/50 split is a measure-zero event, your corrected evaluator keeps the same `>=`, and you never run the threshold sweep you say is required; what does this finding change?"

**可执行修法**
- 引用 CellBinDB 原文的 "greater than 0.5"，把发现写成"文档与实现不一致"（这比"指标有缺陷"强得多，也避开了"你在挑 Kirillov 定义"的质疑）。
- 要么把这个发现降为脚注，要么跑多阈值扫描，报排序稳定性与匹配落在 0.5 附近的比例。
- 说明为什么修正评测器保留 `>=`（可比性），并给用户一个明确的建议（例如"报告 0.45/0.5/0.55 三个阈值"）。
- 对齐 `corrected_eval.py` 的 docstring（"standard PQ convention"）与正文（"strict inequality"）。

**严重度：严重。** 这是三条贡献之一，但目前是一条轶事 + 一个自己不修的选择。

---

## 四、对五个"已知薄弱处"的独立判断

| # | 问题 | 我的判断 | 依据 |
|---|---|---|---|
| 1 | 6,448 是否被单张坏图主导，摘要/结论是否处理干净？ | **部分成立：披露充分，但没有"处理干净"。** 摘要 L61-64 与 §3.3 L469-476 的披露是加分项；新版 Discussion L1173-1182 还专门辩护。但摘要第一句仍是 6,448，结论 L1230 仍以 6,448 开头，L1231-1232 才说"排除后 983"；干净口径 983 的**后果**没有量化（没有 baseline 的 Δ）；`tab:cascade` 的 worst case 也是同一张图。**建议：以 983 为首要，6,448 降为脚注；重跑 `tab:cascade` 排除坏图。** | 摘要 L58-64；结论 L1227-1235；`tab:cascade` L644-645；`instance_audit.csv` 第二大 tile=768 |
| 2 | 修正评测器自己用 `>=`，却被用来批评官方 `>=`？ | **不是"自相矛盾"，而是"发现太薄"。** 论文明确披露 L511-514 "retain the original's >= ... disclosed rather than removed"，逻辑上站得住；但这也意味着贡献 (2) 不能声称"修正了阈值问题"。更强的版本是引用 CellBinDB 原文 ">0.5"，写成"文档/实现不一致"，并跑阈值扫描。**目前这节读起来像"我们发现了一个恰好 0.5 的边界情况，然后决定不改"。** | §3.4 L478-489；§4.1 L508-514；`cell_eval_multi.py` L212-216；CellBinDB 原文 "greater than 0.5" |
| 3 | 单种子 + A5 崩盘是否如实反映？ | **不成立（没有如实反映）。** 新版摘要 L89-93 与 Discussion L1160-1171 承认"margin 没扛过种子方差"，这是进步；但没有报 0.1490、没有报 A0/A5 的 sd、没有报 A5 的 sd 是 A0 的 3.4 倍、没有报"报的 A5 是三种子最大值、A0 是最小值"。更糟的是，新版把不稳定归因给 "training protocol"，而现有三种子表不支持这个归因。**这是 selective disclosure 的边缘。** | `结果-第一轮.md` L57-73；摘要 L89-93；Discussion L1160-1171 |
| 4 | Related Work 是否把"审计/可复现性"这条线定位准确？ | **基本准确，但不够锋利。** 第 7 段（L322-340）引 Maier-Hein 2018/2020、Hirling 2024、Kapoor 2023、Heil 2021，用 "one step earlier" 区分"指标/报告/研究设计"，Hirling 的引用也确实是支撑的（我核了摘要）。问题是：(a) 没有引任何"细胞分割标注质量/标签错误"的文献（CTC、LIVECell 一类），而本文审的正是标签；(b) "one step earlier" 的对象是"读标签文件的代码"，但本文的发现同时是"数据表示"（instance vs semantic），不只是代码；(c) 没有回答"既然 Hirling 已证明排行榜会变，你的新意是什么"。**建议补 1-2 篇细胞分割评测/标注质量文献，并把新意写成"可复核的源码级 label-path 反例 + 修正评测器 + 对后果的测量"。** | Related Work L322-340；Hirling 2024 摘要；Refs |
| 5 | "架构层创新（闭环）"是否站得住？ | **不成立（作为"架构创新"）。** 两遍固定计算不是 loop；侧挂模块不改主语义头（§5.8 L872-877 自己说的）；CRF-as-RNN/feedback 一线没引；"the network's own output reshapes the representation on which its next prediction is made" 对 CRF-as-RNN 也成立。**作为"一个两遍的、侧挂的分区/边界精化模块"，它是合理的工程贡献；作为"架构层创新/闭环"，它站不住。** | §1 L195-205；`fig:loop` L210-218；§5.8 L872-877；Related Work 缺 CRF/feedback |

---

## 五、实验缺口清单

### 5.1 必须补（不补就不能投）

| # | 缺口 | 对应论断 | 成本 | 说明 |
|---|---|---|---|---|
| M1 | **A1 motif pruning** 在真实预测图上跑（A0/A6 的预测 → 剪枝 → 重出实例 → 评测） | §6.4 L996-997 "decisive comparison"；D3 L1193-1194 | 评测 + 图剪枝，无需训练 | 不跑 A1，D3 不可判，负结果不可证伪 |
| M2 | **A7 同参数 dense 对照** | §6.4 L1016；"机制 vs 容量" | 1 组训练 × 种子 | 现在无法把增益归因于机制 |
| M3 | **≥3 种子 × 所有臂 + mean±sd + 按 seed 配对 + group-level CI** | §4.2 L966-968；§4.3 L572-573；D1 | 每组 2 个额外种子（4090 上约 6 min/组） | 必须报 A5 的 0.1490 与 1/3 退化；不能只报最大值 |
| M4 | **外部基线**：SAM2-UNet、Cellpose3/4、cellSAM、U-Net，同 split、同后处理、两条路径 | `tab:corrected` L947-952；§4.2 L958-968 | 推理 + 评测 | 没有基线就没有"后果"，也没有排名变化 |
| M5 | **全量微调对照**，或**删掉** `fig:arch`/§5.5 的声明 | L778、L766-769 vs L921-923 | 高（显存/学习率）或零（删声明） | 二选一；默认删声明 |
| M6 | **2×2 分解**（GT 二值/实例 × 预测二值/实例）+ **二值输入上的等价性测试** | §4.1 L508-514；`tab:corrected` | 纯评测 | 把 +0.1026 拆成 GT 侧/预测侧/实现侧 |
| M7 | **全库语义掩膜 = instance>0 的核验**（下载 1,044 张 `-mask.tif`，或随机抽样并给 bound） | §3.2 L425-429；Threats L587-590 | 下载 + 比对 | 现在只说 "paired tiles"，没给 N；这是全库 accounting 的前提 |
| M8 | **多阈值扫描**（0.2/0.4/0.5/0.55/0.6/0.8），至少 A0/A6 + 一个基线 | §3.4 L478-489；Threats L609 | 纯评测（官方有 `--multi_threshold`） | 把"阈值敏感性必须报告"从口号变成数据 |
| M9 | **评测分辨率一致性**：native vs 352² 的 merge accounting；或改在 native 分辨率评测 | §3.2（native）vs §6.1 L918-920（352²） | 分析 + 评测 | 审计数 983 是 native，模型评测是 352²；nearest-neighbour 缩放可能改变接触结构 |
| M10 | **split 组成表**：每个 split 的 tile/group/stain 分布 + SHA-256 | §6.1 L916-918 | 纯统计 | 14 个 test group 的 CI 会很宽；读者需要知道最大组落在哪个 split |
| M11 | **60 个 `\pend` 全部填掉**（`tab:errors`、`tab:subgroup`、`tab:efficiency`），`tab:subgroup` 用 test split 的 155 张而不是 cohort 的 1,044 | L972-988、L1078-1096、L1100-1115 | 评测 + profiling | 现在 Table 10 的 "Tiles" 列加起来是 1,044，和 test 的 155 对不上 |
| M12 | **Data/Code Availability**：仓库 URL、Zenodo DOI、license、split SHA、命令 | L67-68、L349-350、L1233-1234 | 打包 | 主要贡献是"released evaluator"，却没有链接；PLOS CB 会直接问 |

### 5.2 可以补（显著增强，但不是 blocking）

- **分区头的 held-out 准确率 / macro-F1**：`analysis_consistency_proxy.json` 已有 window accuracy 98.6% vs majority 96.0%、macro-F1 0.489；报出来能证明"头能学"，而不是只有窗口计数。
- **学习曲线 / 收敛检查**：20 epoch 是否足够；A0/A5 的 PQ vs epoch，排除"欠训练导致的压缩"。
- **Watershed 参数敏感性**：threshold 0.5、spacing 3、sigma 1.0 是验证集定的；给一个小的网格，证明排序不依赖它。
- **零初始化修正 + 重跑种子**（`结果-第一轮.md` L75-79 的假设）：如果稳定了 A5，负结果可以翻成"稳定性修复"。
- **983 的逐 tile 分布图**：排除坏图后的 histogram，配 1-2 个可视例子。
- **零边接触性质的来源分析**：clean cohort 里 102,436 个标签、0 个 4-连通合并，这个"没有两个实例共享一条边"的性质很像算法生成的掩膜；查一下标注流程（CellBinDB 的 Zenodo 描述说标注是 model annotation + 人工修改 + 专家复核），能加强"标签未针对实例语义校验"的论证。
- **Confidence-weighted window aggregation**：§5.4 L712-714 提到但没做；可以作为一个小消融。
- **3×3 窗口的受限分区族**：回应 Bell(9)=21,147 的论证；不必全做，取 2-block 子集即可。
- **外部数据集**（LiveCell / MoNuSeg 子集）：不是本文 scope，但能回答"这个 bug 是否普遍"。
- **与 CellBinDB 已发表 PQ 的对比**：如果能拿到 benchmark 的 prediction files，就能把"published number 是否受影响"从"不主张"变成"可核对"；拿不到就维持现在的 scope 声明。

### 5.3 不必补（做了也不增加多少，或超出 scope）

- **SOTA 比较 / 打败已发表方法**：论文明确不主张（Related Work L346-347），不必补。
- **更多数据集来做审计**：本文 scope 是一个 pinned benchmark；多数据集会稀释"源码级"的具体性。
- **3D / nucleus-specific 结论**：Limitations L1205-1207 已排除。
- **新指标 / 新解码器族**：不是本文贡献。
- **更大的窗口**：Bell 数的论证已经足够。
- **完整 CellBinDB 训练协议**：688 张/20 epoch 的受控研究可以接受；但要在 Limitations 里写清"绝对 PQ 低，不能当 SOTA"，并加收敛检查。
- **人工评估分割质量**：不是本文问题。

---

## 六、写作层面的问题

### 6.1 过度声明 / 框架不一致

1. **"no gain" vs "−35%/−22% / quarter"**：见风险 1。这是最严重的一处；同一篇稿子里"不报大小"和"报了大小"并存。
2. **"the measured upper bound on the gain over a parameter-free structural rule is small"**（L202-203）：这是"结构规则删不掉的错边比例"的上界（1.17% at 5%），不是**PQ 增益**的上界；而且 A1 没跑。改成 "an upper bound on the share of wrong links a structural rule cannot reject, not on the PQ gain"。
3. **"removes self-contradictory groupings by construction"**（摘要 L76）：只在**单个 2×2 窗口内**成立；全局图仍可能不可传递（Related Work L256-258、Limitations L1209-1213 自己承认）。摘要加 "locally"。
4. **"the measured bounds on what such a module can contribute"**（摘要 L80）：这些是**标签信号**的界（informative windows、mixed cells、redundancy），不是**性能**的界；改成 "bounds on the label signal available to such a module"。
5. **"the first-pass decision need not be a valid set partition; it is a set of pairwise judgements"**（§5.4 L704-707）：与 §5.2 "the head emits 15 logits ... one of the 15 partitions"（L652-660）冲突。应改成"每个窗口内是合法分区；跨窗口平均后的全局图可能不可传递"。这是概念不清，审稿人会以为作者自己没想清楚。
6. **"pre-registering the conditions"**（摘要 L88-89；§6.4 L1184）：没有注册记录/时间戳；D3 因 A1 没跑而不可判，D1 因没有 CI 而不可判。要么把分析计划存到 OSF/GitHub 并给日期，要么改叫 "a priori analysis rules stated before the final runs"，并在表里逐条给 D1-D5 的状态。
7. **"self-supervised consistency constraint ... ground-truth disagreement exactly zero over 870,444 checks"**（摘要 L77-79）：GT 一致率 = 1 是**构造上必然**（两个窗口读同一张 mask，§5.5 L722-725 自己说了）；870,444 是一个 sanity check，不是"测量结果"。摘要不要把它写成发现；正文可以说"we verified the expected identity as a sanity check"。
8. **"the instability belongs to the training protocol"**（摘要 L90-92；Discussion L1163-1165）：见风险 3；现有数据不支持这个归因。
9. **"structure-only rules are silent at the error rates a competitive model operates at"**（摘要 L84-85；Intro L181-182；Discussion L1153-1156）：见风险 5；表的意思是"全删"，不是"沉默"；而且 1% 是假设，不是测出来的模型 operating point。

### 6.2 术语 / 数字不一致

1. **"six stains" vs 四行 stain**：§6.1 L917-918 说 "all six stains appear in every split"；`tab:subgroup` L1090-1093 只有 H&E/DAPI/ssDNA/mIF 四行；`instance_audit.csv` 也只有四个生物 stain。六个是 manifest 的**目录标签**（含 `10×Genomics_HE` / `10×Genomics_DAPI`）。定义一次，全文统一；建议写 "four stains (six directory labels)"。
2. **"37 connected components"**（Limitations L1217-1218）：坏图是 37 个 4-连通、**35 个 8-连通**（§3.3 L462-463）；pinned path 用 8-连通，应该说 35。
3. **`tab:subgroup` 的 "Tiles" 列**：1,044/405/303/276/60 加起来是 **cohort 的 1,044**，但评测是 test split 的 **155**（L916-918）。要么改成 test split 的 tile 数，要么把列名改成 "cohort tiles" 并另加 "test tiles"。
4. **"58 assertions" vs 18 行表**：`tab:synth` 列了 18 个 case；正文说 58 个断言。不是错误，但应写 "18 representative cases from the 58 assertions"，并把完整清单放补充材料。
5. **"the benchmark understates by roughly a quarter"**（L964-965）：两个压缩是 −35% 和 −22%，"roughly a quarter" 是它们的平均；而且都是单种子。改成 "22–35% in this single-seed run"，或删掉。
6. **"4.5M of 216.5M" vs "full encoder fine-tuning"**：见风险 4。
7. **A=4 / 1/4 的口径**：正文现在一致（L861-870、L898-904），早先 A=s/2 的错误也披露了（L900-904），这是加分项；但要确保 PDF 里的图（`fig:arch`）也只出现 A=4，不要再有 "1/2" 的旧版本混入。
8. **数据集的 109,083 vs 107,936**：CellBinDB 的 Zenodo 描述（`10.5281/zenodo.14312044`）写 "109,083 cell annotations"，稿件写 107,936 labels。数字口径可能不同（semantic vs instance，或版本差异），但审稿人如果看到会问；建议加一句脚注解释，或避免把 107,936 说成"数据集的总标注数"。

### 6.3 图表与正文不符

1. **`fig:arch`（L771-790）**："Green marks this work: full encoder fine-tuning"（L778）vs §6.1 L921 "frozen"；图里（`draw_arch_A2.py` L147-149）也写着 "this work: full encoder fine-tuning"。
2. **`fig:loop`（L207-220）**："closed loop" vs §5.8 L872-877 "side-attached ... main forward path is unchanged"；两遍固定计算不是 loop。
3. **`tab:corrected`（L936-956）**："Rank change" 列全是 "--"，正文却说 "preserving the ordering in this run"；要么把真实排序写进表，要么删掉这一列。
4. **`tab:ablation`（L999-1019）**：caption 说 "The decisive comparison is A6 against A1"，但 A1 是 "not run"；这张表目前撑不起 caption。
5. **`tab:subgroup`（L1078-1096）**：cohort 的 1,044 vs test 的 155；见 6.2。
6. **`tab:cascade`（L632-648）**：worst 5,130 是坏图（第二大的 tile 只有 768 个标签）；表注应写明 "all 1,044 tiles, including the degenerate file"，并给 clean-cohort 版本。
7. **`tab:synth`（L524-554）**：18 行 vs 58 断言；见 6.2。
8. **"undefined quantities are returned as None rather than NaN, so a mean cannot silently absorb them"**（L502-503）：`corrected_eval.py` 的 `macro_average`（L279-295）实际上会把 `None` 丢掉再平均（只额外报 `__n`）。这不是"cannot silently absorb"，而是"can absorb, but reports n"。改写成 "we report the count of contributing images per metric"。

### 6.4 引用与论断不匹配

1. **`shi2025cellbindb` 被用来支撑"stain 与 tissue/species/source 混杂"**（L284-285 的 `\citep`；L594-595 是同一论断的未引用版本）：这是**本项目自己的测量**（`instance_audit.csv` 的交叉表），不是数据集论文的结论。拆成："the benchmark provides stain labels \citep{shi2025cellbindb}; in this cohort we find they are confounded with ..."。这是 R3 类问题，审稿人会直接指出"citation does not support the claim"。
2. **`chen2016recursive` 被用来支撑"recursive or scale-predicting region merging"**（L246-248）：该文题目是 "Learning to Segment Object Candidates via Recursive Neural Networks"，不是区域合并；`related_work_notes.md` 的 R5 也承认只读了二手描述。要么删掉，要么换成真正的 region-merging 文献。
3. **`hou2019dapnet` "two-stage adaptation across stains"**（L279-280）：DAPNet 是 dual adaptive pyramid，不是 two-stage；措辞要改。
4. **`andreux2020siloed` "per-centre normalisation"**（L280-281）：该文是 siloed federated learning；"per-centre normalisation" 的描述需要核对。
5. **Cellpose3 / Cellpose4 / cellSAM 在 `tab:corrected`（L950-952）里没有引用**：补三条 refs；否则审稿人会问"这些方法是什么"。
6. **"the original panoptic definition requires a strict inequality"**（L130-132、L159-160、L483-484）：最好同时引 CellBinDB 原文的 "greater than 0.5"；这样从"你在挑 Kirillov"变成"benchmark 自己的文档与代码不一致"。
7. **Related Work 第 7 段（L322-340）**：Maier-Hein 2018/2020、Hirling 2024、Kapoor 2023、Heil 2021 都用得对（我核了 Hirling 摘要）；但缺"细胞分割标注质量/标签错误"的文献（CTC、LIVECell 一类），也缺"benchmark 代码审计"的具体先例。补 1-2 篇，并把"one step earlier"的新意写实。
8. **2026 年的引用**（`mendelson2026boundary`、`mittal2026safvit`、`fu2026segwithu`、`borges2024softdice`）：非常新；投稿前逐条再核一遍 venue/pages/DOI，尤其是 `borges2024softdice` 的 DOI 年份段（`s10994-026-...`）看起来不寻常。我不主张它们是错的，但"2026 集群"容易被审稿人抽查。

### 6.5 事实错误（可当场核对）

1. **"mIF appears only in liver"**（L165）：`instance_audit.csv` 里 mIF 是 **liver 49 / spleen 4 / thymus 7**（全部 mouse）。这句话是错的。改成 "mIF is largely confined to liver (49/60), with 7 in thymus and 4 in spleen"。
2. **"the rule removed 0 of 1,575"**（Intro L181-182、§4.5 L1048-1049、Discussion L1153-1155）：与 `tab:blindspot` L1069 的 "Survive 0" 相反。见风险 5。
3. **"37 connected components"**（L1217）：应为 35（8-连通）。
4. **"Seed variation is reported separately"**（L572-573）：全文没有种子方差表。改成 "Seed variation is reported in Section X / Supplementary Table Y"，并真的放进去。
5. **"a mean cannot silently absorb them"**（L502-503）：代码会丢 `None`；见 6.3。
6. **"all six stains"**：见 6.2。
7. **109,083 vs 107,936**：见 6.2；至少加脚注解释。

### 6.6 可复现性 / 投稿材料

- **没有 Data/Code Availability 段**：L67-68、L349-350、L1233-1234 三次说 "we release"，但没有 URL、DOI、license、split SHA。主要贡献是 released evaluator，这在 PLOS CB/MIA 是硬伤。补：GitHub/Zenodo 链接、license（上游 MIT/Apache 兼容）、split 文件 + SHA-256、精确命令、以及在 README 里写清"哪些派生自上游"。
- **`analysis_scale_for_gfb.py` 的路径**：正文 L810 写的是这个名字，实际文件是 `audit/scale_check/scale_for_gfb.py`；统一命名。
- **摘要长度**：约 500 词；PLOS CB 的上限约 300 词。压缩时保留 6,448/983 的分账（这是最重要的诚实性证据），删掉方法细节（A=4、81.49% 等可以放正文）。
- **作者信息 / CRediT / funding / competing interests**：现在是 "Anonymous Authors"；投稿前补齐。
- **PDF 与 tex 同步**：我审查时 PDF（11:32:38）与 tex（11:32:33）是同步的；但稿件在审查期间被改过一次（10:55 → 11:32），投稿前要确认最终 PDF 是从最终 tex 编出来的，且所有 `\pend` 都已消失。

---

## 七、如果只能改三处

### 第一处：统一论点（收益最大，因为现在的"半改"状态最伤）

**改哪里**：摘要 L89-93、Intro L184-187、Discussion L1140-1145/L1160-1171 与 §4.2 L958-968、`tab:ablation` L1010-1016、`tab:interaction` L1021-1038 三者之间，二选一。

- **选审计主线（推荐）**：删 §4.2 的 −35%/−22% 与 "roughly a quarter"；删 `tab:interaction`；把 `tab:ablation` 的 A5/A6 移到 "preliminary, single-seed, not interpretable" 附表或删除；Results 只报审计 + `tab:scale` 的边界分析。这样全文与 "we claim no gain" 自洽，审稿人看到的是一篇"审计 + 负结果"的完整论文。
- **选方法主线**：撤回 "no gain / being re-run"，补 ≥3 种子 + CI 后再报这组数字；同时必须跑 A1/A7。

**为什么收益最大**：现在审稿人只要并排读摘要和 §4.2，就会认定作者没有收敛；这比任何单个实验缺失都更致命。

### 第二处：把中心表做实（给论文一个"结果"）

**改哪里**：`tab:corrected`（L936-956）+ §4.2。

- 至少补 SAM2-UNet、Cellpose3/4、cellSAM、U-Net 的四条基线；两条路径都评；`Rank change` 列填真实值；给 group-level CI。
- 跑 A1（真实预测图上的 motif pruning）和 A7（同参数 dense）；把 `tab:ablation` 的 "not run" 去掉。
- 如果排序确实不变，就明确写"绝对分数不可比，排序未变"；如果变了，这就是全文最强的结果。

**为什么收益最大**：审计的"so what"目前是空的；有了多方法 + 排名变化，这篇论文才有"社区为什么要读"的答案。

### 第三处：一小时能做完的"声明—证据"对齐（成本最低，止损最大）

**改哪里**（四处小改，不需要新实验）：

1. **`fig:arch` L778 + §5.5 L766-769**：删掉 "full encoder fine-tuning"（或补全量微调实验）；把编码器改画成 frozen，正文说明 4.5M/216.5M。
2. **三处 "removed none of 1,575"**（L181-182、L1048-1049、L1153-1155）：改成与 `tab:blindspot` 一致的"0 survive = 1,575 全被删"，并把 "silent" 改成"低密度下会删光，因而在真实图上可能误删真边"。
3. **"mIF appears only in liver"**（L165）：改成 49/60 liver、7 thymus、4 spleen。
4. **`tab:subgroup` 的 1,044 vs test 155**（L1089-1093）：改成 test split 的 tile 数，或把列名改成 "cohort tiles"。

**为什么收益最大**：这四处都是审稿人五分钟内能核对的；不改，读者会怀疑"其他数字是不是也这样"。改完，至少"作者是认真的"这一印象能保住。

> 如果还能有第四处（几乎零成本）：把 §3.4 的 "original panoptic definition requires a strict inequality" 改成同时引 CellBinDB 原文的 "greater than 0.5"。这把"你在挑 Kirillov"变成"benchmark 自己的文档与代码不一致"，是全文最便宜的一次加强。

---

## 附录 A：关键数字 / 引用核查表

| 稿件位置 | 稿件值 | 源文件 | 核查结果 |
|---|---|---|---|
| 摘要 L58-64、§3.2 L431-436 | 1,044 tiles / 232 affected / 6,448 / 5,465 / 983 | `instance_audit_summary.json`、`analysis_merge_accounting.json` | ✓ 全部一致（232=22.22%，231=22.15%，983/102,436=0.96%） |
| §3.2 L447-453 | 39 tiles >255，最大 5,501 | 同上 | ✓ |
| §3.3 L458-467 | 5,500 labels；median area 1 px；97.1% ≤4 px；37 4-conn / 35 8-conn | `analysis_merge_accounting.json`（degenerate_tiles） | ✓ |
| §4.2 L556-565 | 88 groups；largest 108 | `instance_audit.csv` | ✓ |
| Intro L165 | "200 human tiles from five groups" | CSV | ✓（CytAssist 50 + Visium 50 + Xenium lung 34 + pancreas 33 + ovarian 33） |
| Intro L165 | "mIF appears only in liver" | CSV | ✗（liver 49 / spleen 4 / thymus 7） |
| §5.5 L724-725 | 870,444 checks / 200 tiles / 100.000000% | `analysis_window_agreement.json` | ✓ 数值；但 GT 一致率 = 1 是构造上必然（sanity check） |
| §4.5 L1044-1046 | 42.95% isolated / 34.03% chain / 23.02% triangle / 76.98% zero-triangle | `analysis_graph_structure.json` | ✓ |
| `tab:blindspot` L1068-1071 | 1,575/4,610/8,822/17,472；0/54/443/2,640；0/18/152/1,037 | `analysis_triangle_blindspot.json` | ✓ 数值；但正文 "removed 0" 与表的 "Survive 0" 相反 |
| `tab:cascade` L644-645 | 1.52/4.41/8.18/14.10；393/1,938/3,615/5,130 | `falsify_designA_v3_cmp.json` | ✓ 数值；5%/10%/20% 的 worst 必然是 5,500-label 坏图（第二大 tile=768） |
| `tab:scale` L831-838 | A=1..32 全表 | `analysis_scale_for_gfb.json` | ✓ 全部一致 |
| §5.2 L652-660、L665-675 | 15 classes；三种对角类出现 0 次 | `analysis_partition_occurrence.json` | ✓（12/15 出现，缺 8/10/11） |
| `tab:ablation` L1010-1015 | A0 0.2053 / A2 0.2819 / A4 0.2146 / A5 0.3294 / A6 0.3378 | `结果-第一轮.md` | ✓ 单种子（seed 1024）；A5 三种子为 0.3294/0.1490/0.2806，mean 0.2530±0.0755；A0 0.2245±0.0220 |
| §4.2 L958-959 | official 0.2352 vs corrected 0.3378，Δ=+0.1026 | `结果-第一轮.md` | ✓ 单种子 |
| §4.2 L962-965 | −35% / −22% / "roughly a quarter" | 由上一行算术 | ✓ 算术；但单种子，且与 L1142-1143 "do not report the size" 冲突 |
| §4.1 L521 | 58 assertions | `synth_cases.py` | ✓ 约 58 个 `check()`（文件里有 59 处匹配）；表只列 18 个 case |
| §6.4 L1011、L1016 | A1 / A7 "not run" | `main.tex` | ✓（这是缺口，不是错误） |
| `tab:corrected` L947-952 等 | 60 个 `\pend` | `main.tex` | ✓（18 + 15 + 15 + 12；`投稿方案.md` 的 79 是旧版） |
| 全文 | "we release a corrected evaluator" | 无 URL/DOI | ✗ 缺 Data/Code Availability |
| Related Work L327-330 | Hirling 2024 "reorder leaderboards" | PubMed 摘要（PMID 37500758） | ✓ 摘要原文："these misinterpretations can alter leaderboards of influential competitions" |
| §3.4 L483-484 | "panoptic definition requires a strict inequality" | Kirillov 2019；CellBinDB 原文 | ✓；CellBinDB 原文写 "greater than 0.5"，稿件未引 |
| 全文 | 数据集 107,936 labels | Zenodo `10.5281/zenodo.14312044` 描述 | 不一致：Zenodo 写 "109,083 cell annotations"；需脚注解释口径 |

---

## 附录 B：一句话给作者

**这篇稿子的审计是好的，"模块"是半成品；把两者绑在一起投，审稿人会用"模块"的问题否掉"审计"的价值。** 先决定它是一篇审计论文还是一篇方法论文，然后只补那条线缺的实验；另一条线要么删掉，要么降级为"bound / negative result"。以现在的状态投出去，最可能的结果是 **reject**，而不是 major revision。
