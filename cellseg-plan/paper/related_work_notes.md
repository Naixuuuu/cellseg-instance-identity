# Related Work 重写说明(related_work_v2)

> 本文件只说明**新写的第 2 节**用了什么、凭什么、哪里需要作者拍板。
> 交付三个文件,均未改动 `main.tex` 与 `refs.bib`:
>
> - `paper/related_work_v2.tex` —— 可直接替换的第 2 节片段(8 个 `\paragraph`,1159 词,不含小标题)
> - `paper/refs_related_work.bib` —— **仅新增 8 条**
> - `paper/related_work_notes.md` —— 本文件

---

## 一、总体结构(8 段)

| # | 段落标题 | 作用 | 引用数 | 其中新增 |
|---|---|---|---|---|
| 1 | Semantic-to-instance conversion in microscopy | 语义→实例的主流转换算子族 | 7 | 0 |
| 2 | Boundary and relation classification | 边界/关系/合并这一类"逐边决策" | 7 | 0 |
| 3 | Mask embeddings and slot decoding | 原型/槽位解码,明确"不是我们的贡献" | 4 | 0 |
| 4 | Conditioning, normalisation and metadata | 条件归一化族,并说明**不用染色标签**的理由 | 7 | 0 |
| 5 | Post-processing as a learned component | 可学习后处理 + 纯结构规则基线 | 4 | 0 |
| 6 | Benchmarks and evaluation practice | 基准与"指标测的是什么" | 9 | 3 |
| 7 | Benchmark auditing, reproducibility, and the object of audit | **新增段**:为"评测实践本身值得审计"提供文献支撑,并给出本文定位 | 5 | 5 |
| 8 | What this paper does not claim | 收口:逐项声明不主张什么 | 1 | 0 |

设计取舍:

- 第 1–5 段逐段以"本文与它的区别"一句收尾,**全部避开 first / novel / state-of-the-art**(机器检查 0 命中,见 §六)。
- 第 7 段是本次新增的定位段。它承担两个功能:(a) 证明"审计评测实践"是有文献传统的、不需要辩解;(b) 把本文的审计对象**下移一层** —— 不是指标定义、不是报告规范,而是"读标签文件的那段代码"。
- 第 8 段不是客套总结,而是把"不主张什么"写成可核对清单(无新指标、无新解码器族、不把模块结果读成对已发表方法的改进)。

---

## 二、新增的 8 条(全部亲自核实)

核实方式:**逐条打开 arXiv abs 页或 Crossref 的 DOI 记录**,以 Crossref 返回的 `container-title / volume / issue / page / title / author` 为准写进 bib(不凭记忆写卷期页)。

| key | 核实链接 | Crossref 返回的卷/期/页 |
|---|---|---|
| `caicedo2019evaluation` | https://doi.org/10.1002/cyto.a.23863 | Cytometry Part A **95**(9): 952–965 |
| `heil2021reproducibility` | https://doi.org/10.1038/s41592-021-01256-7 | Nature Methods **18**(10): 1132–1135 |
| `hirling2024metricmisinterpretations` | https://doi.org/10.1038/s41592-023-01942-8 | Nature Methods **21**(2): 213–216(2023-07-27 在线) |
| `kapoor2023leakage` | https://doi.org/10.1016/j.patter.2023.100804;预印本 https://arxiv.org/abs/2207.07048 | Patterns **4**(9): 100804 |
| `maierhein2018rankings` | https://doi.org/10.1038/s41467-018-07619-7 | Nature Communications **9**: 5217 |
| `maierhein2020bias` | https://doi.org/10.1016/j.media.2020.101796 | Medical Image Analysis **66**: 101796 |
| `maierhein2024metricsreloaded` | https://doi.org/10.1038/s41592-023-02151-z;预印本 https://arxiv.org/abs/2206.01653 | Nature Methods **21**(2): 195–212 |
| `reinke2024pitfalls` | https://doi.org/10.1038/s41592-023-02150-0;预印本 https://arxiv.org/abs/2302.01790 | Nature Methods **21**(2): 182–194 |

**核实过程中值得留档的一处纠错:** 我最初按记忆把 "Metrics reloaded" 记成 arXiv:2302.10663,打开后发现该编号是 *RealFusion*(单图 360° 重建),与主题无关;正确编号 **2206.01653** 是从 Reinke 2024 的 arXiv 页脚注("text overlap with arXiv:2206.01653")追到并当面打开的。这说明**凭记忆写编号会错**,所以每条都以打开后的页面为准。

另外两条是"顺着参考文献找到、再独立验证"的:
- `hirling2024metricmisinterpretations` 是在 Reinke 2024 的参考文献表里看到后单独开 DOI 核实的。**这是本次新增里与本文最近邻的一篇**(见 §四 R2)。
- `maierhein2018rankings` / `maierhein2020bias` 是同一研究线的两篇,分别支撑"排名不稳"与"挑战赛该报告什么"。

**为什么这 8 条是必要的(而不是凑引用):**
- 第 6 段需要"细胞/核分割的指标本身测不准"的先例 → Caicedo 2019(其摘要明确写"常用指标无法刻画细胞图像中相关的误差模式")。
- 第 7 段需要一条完整的证据链:指标被误读会改排行榜(Hirling)→ 排名对数据划分/评分方案/标注者不稳(Maier-Hein 2018)→ 指标选择需要问题指纹(Maier-Hein 2024)与陷阱分类(Reinke 2024)→ 挑战赛该披露什么(BIAS 2020)→ 更大范围的复现/泄漏问题(Kapoor 2023;Heil 2021)。

---

## 三、复用的 35 条(全部来自 `refs.bib`,未删改)

按段列出:

- 第 1 段:`graham2019hover`、`stringer2021cellpose`、`schmidt2018stardist`、`mendelson2026boundary`、`lux2020marker`、`wolf2017learned`、`zhang2025fourcolor`
- 第 2 段:`ronneberger2015unet`、`takikawa2019gated`、`turaga2009maximin`、`chen2016recursive`、`lv2023deepmerge`、`liang2025ceb`、`chen2025geo`
- 第 3 段:`cheng2022maskformer`、`yu2022kmax`、`debrabandere2017discriminative`、`abbas2021panoptic`
- 第 4 段:`perez2017film`、`lemay2021metadata`、`yu2019regionnorm`、`oh2022adain`、`hou2019dapnet`、`andreux2020siloed`、`mittal2026safvit`
- 第 5 段:`liao2019db`、`lv2023deepmerge`、`kirillov2019pointrend`、`kofler2022blobloss`
- 第 6 段:`ma2024multimodality`、`shi2025cellbindb`、`lou2023multistream`、`kirillov2019panoptic`、`borges2024softdice`、`fu2026segwithu`
- 第 7 段:`——`(全为新增)
- 第 8 段:`xiong2026sam2unet`

`refs.bib` 里本次**未引用**的两条:`sun2026coinsnet`、`benou2025concept`(与本节各段主题均不贴合,未硬塞)。

**与旧稿的差异**:旧稿把 `abbas2021panoptic`(可微 PQ 代理)、`zhang2025fourcolor`(四色)、`chen2025geo`(过分割纠正)、`takikawa2019gated`(形状流)、`ronneberger2015unet`(边界加权)等条目**遗漏或归错段**,本版按"它们实际解决的问题"重新归位。

---

## 四、偏强、需要作者复核的论断(按风险从高到低)

> 下列每条我都按"宁可弱一点"处理过;但有些是**只能由作者用实验数据决定**的,标出来。

**R2(最重要,建议优先拍板)· 第 7 段与 Hirling 2024 的边界。**
Hirling 等已明确说"同一名字下并存多种定义、误读会改变重要竞赛的排行榜"。这是本文最容易被一击打穿的位置:"既然已经有人证明排行榜会因指标误读而变,你的审计新在哪?"
当前写法用一句 "These works address the metric, the reporting or the study design; the artefact we examine is one step earlier..." 划界,并补了一句 "We do not suggest that this step has gone unexamined" 以避免暗示他人遗漏。
**需要作者决定的是:**要不要再硬一点,直说"这些工作把'被评测的标签文件即数据集文档所述之物'作为前提,而本文审计的正是这一前提"。我这版选择了保守表述,因为"(它们)把……作为前提"是对他人工作的概括,我不能替作者担保。

**R1 · 第 5 段 "at the error rates a competitive model operates at, the rule is silent"。**
这句落在 `当前方案与理由链.md` G11(1% 假阳性时结构规则删 0 条边),但正文里**没有写出 1% 这个数**(我怕与实验节的最终 operating point 冲突)。若实验节最终报告的假阳性率不是 1%,这句必须改写;若就是 1%,建议直接写 "at the 1% false-positive rate we measure"。

**R3 · 第 4 段 "in this data stain is confounded with tissue, species and acquisition source \citep{shi2025cellbindb}"。**
这是**本项目自己的测量**(决策记录 §2.5),却挂在数据集论文的引用上。两种改法:(a) 保持现状,但实验/审计节必须有同一句并给 88 组统计;(b) 拆成 "the benchmark provides stain labels \citep{shi2025cellbindb}; we find they are confounded with..."。请作者择一,并确保与 §3 措辞一致。

**R4 · 第 1 段 "Except where the operator is itself trained end to end \citep{wolf2017learned}, the step ... is fixed at inference time and absent from the training objective"。**
这是对一整族的概括。同一节里 `liao2019db`(可微二值化)、`abbas2021panoptic`(可微组合优化)本身就是反例,虽然它们不在"细胞分割转换算子"这一族里。若审稿人较真,可改成 "In the pipelines we build on, ..."。

**R5 · 第 2 段 "All of these predict edge-wise decisions"。**
对 `liang2025ceb`(边界二分类)、`lv2023deepmerge`(合并尺度)、`turaga2009maximin`(亲和图)成立;对 `chen2016recursive`(递归候选分割)我只读到项目记录层面的描述,**未逐句核原文**。建议改为 "boundary- and merge-based methods of this kind predict edge-wise decisions",或作者核对后保留。

**R6 · 第 1 段对 `zhang2025fourcolor` 的描述。**
我写的是"a labelling derived from the four-colour theorem recasts instance segmentation as four-class semantic segmentation",这是**标题级**描述。四色定理要求平面图 ≤4 邻接,实际论文如何处理 >4 个实例相邻的情况(是否退化为更多类、是否加约束)**我没有核实**。若作者要保留这句,建议读一遍原文再定。

**R7 · 第 8 段 "we do not read our module's result as an improvement over published methods here"。**
这句把全文钉在"受控评估/上界"的框架上。若 A0–A7 跑完后模块确实明显优于基线,这句必须改;反之若维持现状,它是很好的保护。**这是全文基调问题,只能作者定。**

**R8(可选)· 第 1 段对 `mendelson2026boundary` 只写了 "a boundary-aware representation"。**
项目记录说是 SDF 头 + MHD 损失,但那是二手描述,我只写到标题级。若要更具体,请作者核对原文后补 "signed-distance"。

**已核对、无需改的一致性:** 第 2 段的 "15 set partitions ... complete graph" 与 `main.tex:493`("15 classes")、`main.tex:501`("read as a complete graph $K_4$; the 15 set partitions of four elements")**一致**,不会出现两处数字打架。

---

## 五、待核(因此**没有**写进正文)

下列条目我在别人的参考文献表里见过,但**没有亲自打开其 abs/DOI 页**,按纪律一律不进正文:

| 候选 | 出处线索 | 状态 |
|---|---|---|
| Kofler et al., *Are we using appropriate segmentation metrics?*, arXiv:2103.06205 | Reinke 2024 参考文献 | 待核(可补进第 6 段) |
| Reinke et al., *Common limitations of image processing metrics: a picture story*, arXiv:2104.05642 | Reinke 2024 参考文献 | 待核 |
| Wiesenfarth et al., 挑战赛结果分析工具箱(arXiv:1910.05121 / Sci. Rep. 2021) | BIAS 参考文献 | 待核(可补进第 7 段) |
| Mais et al., *PatchPerPix for Instance Segmentation*, ECCV 2020, DOI 10.1007/978-3-030-58595-2_18 | Metrics Reloaded 参考文献 | 待核(与第 2/3 段的"逐像素亲和→实例"最贴近,补上会更强) |

另外:**没有检索到**(不等于不存在)一篇"专门审计某个 CV/医学影像基准的**评测代码实现**(而非指标定义)"的论文。第 7 段的定位句因此写成"审计对象下移一层",而不是"此前无人审计过实现"。若作者知道这样的先例,应补进第 7 段。

---

## 六、自检结果

| 检查项 | 结果 |
|---|---|
| 段落数 | 8(要求 6–8) |
| 词数 | **1159**(不含 8 个小标题)/ 1201(含小标题);要求约 900–1200 |
| 引用键总数 | 43 个 distinct(8 新增 + 35 复用) |
| 引用键存在性 | 43/43 可解析;8 条新键在 `refs_related_work.bib` |
| 禁用措辞 | first / novel / state-of-the-art / SOTA:**0 命中** |
| 括号配平 | `{}` 50/50 |
| 编译 | 在 `%TEMP%` 下用与 `main.tex` 相同的 preamble(natbib numbers + hyperref)编译:`pdflatex → bibtex → pdflatex ×2` 通过;**无 undefined citation、无 BibTeX warning**、无 ≥2 位 badness 的 overfull hbox |
| 未改动的文件 | `main.tex`、`refs.bib` 均未修改(编译测试在临时目录做,不在工程目录留文件) |

---

## 七、集成时唯一必须改的一行(留给作者)

`main.tex:1010` 目前是:

```latex
\bibliography{refs}
```

因为新条目放在独立文件里(任务要求不改 `refs.bib`),集成时需改为:

```latex
\bibliography{refs,refs_related_work}
```

然后把 `main.tex` 第 200–266 行(旧的 `\section{Related Work}` 到 `\section{Audit of the Ground-Truth Path}` 之前)整段替换为 `related_work_v2.tex` 的内容即可。该片段已自带 `\label{sec:related}`,正文其他位置没有 `\ref{sec:related}`,替换不会打断交叉引用。
