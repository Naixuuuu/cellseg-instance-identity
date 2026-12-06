# `narrative_v1.tex` 说明:故事线怎么落的、哪些是改写、哪里留白

> 交付物:`cellseg-plan/paper/narrative_v1.tex`(三段英文替换文本)与本文件。
> **未改动 `main.tex`、`main-zh.tex`、`refs*.bib`、图片或任何既有文件。** 本次只新增这两个文件。

---

## 0. 用法与替换范围

| 段落 | 替换 `main.tex` 的哪几行 | 备注 |
|---|---|---|
| Introduction | 93–182(`\section{Introduction}` 到 "What the architectural change is, and is not." 段落末尾) | **184–197 的 `figure*`(`fig:loop`)不替换、不移动**;新版导言最后一段仍引用 `Figure~\ref{fig:loop}` |
| Discussion | 1096–1116(`\section{Discussion}` 到 "Why the modelling contribution..." 段末) | **1118–1133 的 `\subsection{Pre-registered discard conditions}` 原样保留**,紧接新版 Discussion 最后一段。新版正文用 `Section~\ref{sec:discard}` 指向它 |
| Conclusion | 1158–1170 | 新加 `\label{sec:conclusion}`(此前没有 label,属新增、不冲突) |

两点纪律性说明:

1. **D1–D5 没有在替换文本里重抄。** 预注册条款在跑完之后改写就不再是预注册;所以只保留原块,正文只做指引。
2. 三段之间没有复制 `figure*`、表格或 `\pend`,所以替换后不会出现重复 label、重复图表或悬空引用。`sec:audit`、`sec:discard`、`fig:loop` 都是 `main.tex` 里已有的 label。

编译自检:在临时目录用与 `main.tex` 相同的前导(含 natbib、graphicx、`draft` 选项避开缺图)`pdflatex` 两遍,4 页,**无 error、无 overfull/underfull box**;未定义引用只剩 `sec:audit`/`sec:discard`/`fig:loop` 与各 citation(单文件 harness 里本来就没有这些 label 与 bib,接回 `main.tex` 后全部有定义)。

---

## 1. 故事线怎么落的

一句话:**先讲"度量预设了身份",再讲"我们本来要做什么、因为读代码而改行",然后(克制地)讲"读代码也推翻了我们自己的三个判断",最后才是四条贡献与边界。**

| 段 | 作用 | 落在哪个真实事件上 |
|---|---|---|
| 1 | 立论:实例指标预设参考标注编码"像素属于哪个对象";存储、加载、消费三层都可能削弱它 | `main.tex` 96–104 的原有立论,只压紧、不改意 |
| 2 | **叙事核心**:本来是做语义→实例模块;为准备监督信号去读官方评测代码;发现到达指标的 GT 不是分发的那份;于是"先审计、再回头做受控实验" | `main.tex` 106–112(原句 "This paper began as a modelling project and turned into an audit." 原样保留为首句)。这是项目记录里真实发生的顺序 |
| 3 | **三处自我更正**(加分项,克制写法):①并集等式 ≠ 零间隙接触;②面积比与前景占比混用;③把 `>=` 当成定义问题 | `项目状态与决策记录.md` §六 第 1、4、5 条。见 §3 的处理说明 |
| 4 | 四条贡献:(1) 审计 (2) 修正评测器 + 0.50 敏感性 (3) 来源分组协议 (4) 一个负结果 | `main.tex` 114–163 的四段结构保留,顺序不变,只把故事线编织进去 |
| 5 | Scope:结论只到所核实的版本/入口/demo;不说任何已发表数字是错的 | `main.tex` 165–169,基本原样 |
| 6 | 架构改动"是什么、不是什么"+ 指向 `fig:loop` | `main.tex` 171–182,压缩约三成,删去重复的"When we return to..."式转折 |

Discussion 的五段各承担一个论点(每段首句是主题句):

1. 审计确立了什么、不确立什么 + 三条可操作建议(读实例标注、拒 8-bit、说明对象是"读到的"还是"重推的")。
2. 后果在**方法比较**上而不只在绝对分数上:修正后差异被拉开;但**不给幅度**(见 §5 留白)。
3. 方法侧为什么只能报"上界":监督稀疏且依赖接入点、窗口冗余 ≤2、结构规则在低错误率下完全沉默;并明写"该测量是在 GT 图上做的,须在预测上复验"。
4. **种子敏感**(单列一段):早期单种子比较的结论被多种子推翻;正在用更稳协议复核;若不能复现则按预注册条款报为受控评估。并明确**不稳定属于训练协议、不属于模块**——无模块的基线同样会崩,所以"回路导致不稳定"是从自己数据里推不出来的结论(见 §3.1)。
5. 两条披露规范:总账与分账一起报、坏图披露而不剔除;"暴露"与"已发生的污染"分开;预注册条款使零结果成为结果。

Conclusion 两段:第一段只陈述审计侧的硬事实(6,448 **与** 983 同句给出),第二段把方法侧写成"有界答案",收尾一句是全文主张的最小形式。

---

## 2. 哪些句子是从现有正文改写的

| 新版位置 | 来源(`main.tex` 行) | 改动方式 |
|---|---|---|
| 导言第 1 段 PQ 定义与"benchmark 遵循此惯例" | 96–100 | 近乎原样;把 "the benchmark literature for microscopy follows this convention" 改为 "microscopy benchmarks that report instance scores follow this convention" |
| "three layers can weaken it independently ..." | 100–104 | 原句是"存储方式、加载方式、计算方式各自独立地削弱它",改为三层并列,语义不变 |
| "This paper began as a modelling project and turned into an audit." | 106 | **原样保留**(这是任务指定的首句) |
| "Preparing its supervision required the instance annotation ... so we read that code." | 106–109 | 原句 "While preparing its supervision we inspected the benchmark's public evaluation code",扩成两句因果,事实未加 |
| "Before asking whether a module improves instance separation, one has to establish that instance separation is what is being measured" | 110–112 | 原样(仅把 one must 改 one has to) |
| 贡献 (1) 的四个源码事实 | 117–122 | 压缩;省略 "only the first page is read" 一条(不影响主张,细节在第 3 节) |
| 贡献 (1) 的 232 / 6,448 / 5,465 / 983 / 231 / 中位 2 | 123–127 | 数字原样;把"先总后分"改成一句内完成,避免总分账被读成两个结论 |
| 贡献 (1) 末句"exposure, not an observed corruption" | 126–127、429–431 | 原句 "We report an exposure of the code path, not 39 corrupted evaluations",改写为正面陈述 |
| 贡献 (2) 评测器四条差异 + 58 条断言 | 130–133 | 原样压缩;断言覆盖项照抄表格 caption 的枚举 |
| 贡献 (2) 的 0.50 与 `>=` 表述 | 133–137、456–467 | 原样保留"是实现的属性、不是指标定义的属性"这一收窄 |
| 贡献 (3) 88 组 / 最大 108 / mIF 只在 liver / 200 张人类图来自 5 组 | 140–145、536–544 | 数字与限定词原样("inferred from filenames" 保留) |
| 负结果段的 0.005%–2.3% / 81.49% / 至多两个窗口 / 结构规则沉默 | 147–163、1018–1033、795–819 | 数字原样;删掉 A=2 上采样与"verify the partition enumeration"两处实现细节(见 §6) |
| Scope 段 | 165–169 | 原样,仅把 "Our audit conclusions" 改 "These conclusions" |
| "What the architectural change is, and is not." 段 | 171–182 | 压缩;删去与原句重复的从句;保留"没有证据表明它改善结果""纠错不保证""全局一致性未证明"三句 |
| Discussion 第 1 段 | 1099–1106 | 保留"只到所核实的版本/入口""不说已发表数字错";把建议扩成三条并加一句与指标解释文献的衔接 |
| Discussion 第 3 段 | 1108–1116 | 保留"监督是少数、冗余 ≤2、结构规则沉默"三句;删掉 1.17% 的"上界"用法(见 §6) |
| Conclusion 首段 | 1160–1170 | 重写句序:先"我们审计了 GT 通路",再把 6,448 与 983 并列;保留 58 / 88 |

**没有从旧稿继承的**:旧 Discussion 的 "negative-leaning evaluation"、旧 Conclusion 以 6,448 单独领起、旧导言 (4) 的两处技术细节。理由见 §6。

---

## 3. 三处自我更正怎么写、为什么这么写

三处都来自 `项目状态与决策记录.md` §六(第 1、4、5 条),是团队真实发生过的判断反转。写法上做了三点克制:

1. **不点名"曾经写进论文/被谁指出"**,只说 "we had taken ... it does not license that inference"。避免把内部过程写成戏剧。
2. **每处只给"错在哪 + 现在凭什么"**,不给错的时间线,也不给当时的错误数字。
3. **不在三例之外展开**:三条各一句,末尾一句 "Each correction narrows a claim." 收束。

| # | 曾说过 | 现在的写法 | 为什么这样写 |
|---|---|---|---|
| 1 | 语义掩膜 = 实例并集 ⇒ 所有实例零间隙接触 | "the equality ... does not license that inference, which needs a count of distinct identities sharing a component, and that count is what the audit then performed" | 这正是第 3 节实际做的异 ID 邻接统计,把"更正"直接接到"方法"上,不空喊严谨 |
| 2 | 面积跨 22 倍(实为前景占比比) | "We had quoted a ratio for object area that was in fact a ratio of foreground cover, two quantities a pixel-level statistic keeps apart." | **不写任何数字**。main.tex 没有面积统计,写出 22 倍会引入正文无法支撑的数;而"像素级统计量测的是前景占比"与第 4 节的 P/R/F1/Dice 定义自洽 |
| 3 | "PQ 允许对半切匹配" | "we had treated the implementation's non-strict IoU comparison as a defect of the panoptic definition, whereas the definition requires a strict inequality, so what can be attributed is a property of the implementation" | 与 3.4 节、4.1 节口径完全一致,不重复也不加码 |

> 注:第 3 节已有"`skimage.measure.label` 不合并不同标签值,我们一开始也弄错了"这一处更正(358–364 行)。**导言没有再讲第四处**,以免导言变成错误清单;三处是任务指定要写的,第四处留在原位。

### 3.1 写作过程中避免的一处误归因(重要)

本文件的第一版草稿把种子不稳定写成了"反馈回路在部分种子上退化",并把这一点当作"机制的性质"。**这是错的。** 2026-11-07 11:30 补记的 `结果-第一轮.md` §6.5 显示:A6 两次运行 0.3378 / 0.1339,B0(vanilla,无 GFB)两次 0.2788 / 0.1823,A5 三次 0.3294 / 0.2806 / 0.1490 —— **崩溃不是 GFB 独有的,vanilla 基线同样会崩**,故不稳属于训练协议(v1:无 warmup、每 epoch cosine、LR 1e-4),不属于模块。

现在的写法把这一点正面写出来:"Runs of the baseline without it degraded as well, so what we observed belongs to the training protocol rather than to the mechanism under study, and attributing it to the feedback loop would have been the wrong inference from our own data."

—— 这一句既挡住了"作者把训练不稳当机制缺陷"的质疑,也避免了另一头:读者以为"模块被证明有害"。两头都不成立:模块的效应在 v1 下**测不出来**。

---

## 4. 数字清单与出处

正文出现的每一个数字(按出现顺序):

| 数字 | 出处(`main.tex` 行) |
|---|---|
| 4 条源码事实、8-bit、8-connected | 337–356 |
| 二进制 demo(reference 与 prediction 均为 0/255) | 58、425–427 |
| 232 / 1,044 / 6,448 / 5,465 / 983 / 231 / 中位 2 | 123–127、409–414 |
| 39 张 >255 | 126–127、425 |
| 58 条断言 | 133、499–500 |
| IoU 恰好 0.50、`>=0.5` | 133–136、456–467 |
| 88 组 / 最大 108 张 / 200 张人类图来自 5 组 / mIF 只在 liver | 140–145、536–544 |
| 15 种划分 | 630–638 |
| 0.005%–2.3% 信息性窗口 | 155、181–182 |
| 81.49% 混合格子(bottleneck) | 155–156、830–832 |
| 至多两个窗口 / 对角一个 | 157–158、698–700 |
| 1,575 条注入错边中 0 条被删(1% 错误率) | 1027–1029 |
| 16 位 / 255 等其余数值 | 同上各处 |

**方法侧 PQ 数值一个都没有引用**(0.2352/0.3378/0.3294/0.0766/0.0499/0.1241/0.0967、三个种子的 0.2245±0.0220 与 0.2530±0.0755、0.1490、0.0285 全部不出现)。按要求改成定性表述,并在 Discussion 明写"不报幅度、只报方向"。

---

## 5. 故意留白的地方(等最终实验数字)

| # | 留白 | 现在的写法 | 数字到位后改哪里 |
|---|---|---|---|
| 1 | 修正协议把方法间差异拉开多少 | "it also separated methods that the pinned path brought closer together. We do not report the size of that effect ... What we claim at this stage is the direction." | Discussion 第 2 段;可换成一句带数的比较(需要 v2 协议下的同一批预测) |
| 2 | 修正 vs 官方两种口径的具体分数 | 完全不出现 | 若最终保留 Table `tab:corrected`,Discussion 可回引一句,但不必复述 |
| 3 | 模块相对基线的增益 | "the margin over the baseline did not survive seed variation" + "we present no gain" | Introduction 负结果段末句、Discussion 第 4 段、Conclusion 第二段 |
| 4 | 是否显著 | 不写"显著/不显著",只写"margin 不大于模块自身的种子波动" | 待多种子 CI(组级重采样)出来后再决定措辞 |
| 5 | A1(motif 剪枝)与 A6 的对照结果 | 只报"GT 图上注入 1,575 条错边、剪掉 0 条",不报 A1 的 PQ | 这是预注册的"生死线",结果出来后 Discussion 第 3 段要加半句 |
| 6 | 复现实验本身 | "The full matrix is being re-run under a stabilised protocol, with a lower learning rate, a warm-up phase and a per-step schedule" | 见 §7 决策 (a)。v2 协议(2026-11-07 已上线:LR 5e-5、linear 100 步 warmup、per-step cosine、边界 BCE `pos_weight` 25→10)跑完 B0/A0/A2/A4/A5/A6 × 3 种子后,这句要换成结果句 |
| 7 | 阈值敏感性 sweep | 只说"定义用严格不等式,实现用 ≥,所以是实现的属性",不报 sweep | 若审稿人要求,第 3.4 节补实验,不在叙事层写 |
| 8 | v2 下的最终分数与显著性 | 完全不出现 | **v1 的数字不进终表**(`结果-第一轮.md` §6.5.2 的处置);叙事层现在不引用任何 PQ,故无需回改 |

第 5 条特别说明:**没有**把"结构规则在 1% 下删 0 条"写成"任何内容感知方法最多只能补 1.17%",那是旧稿的越界用法,已删(见 §6)。

---

## 6. 删掉的原有过度声明(逐条)

| # | 旧稿位置与原话 | 为什么删/改 |
|---|---|---|
| 1 | Discussion(1113):"the share of wrong links that a structure-only rule cannot reject is only 1.17% at a 5% error rate, **which caps what any content-aware alternative can add**" | 两个问题:①1.17% 是"注入错边中落在三角形里、剪不掉的占比",不是"任何内容感知方法的上界";②该测量在 **GT 图**上做,预测图可能更稠密(项目记录 G12 明确标为"未在真实预测上复验")。新版改成"1,575 条中删 0 条(1%)"这一可直接核对的事实,并明写"measured on ground-truth graphs, not predictions ... must be repeated" |
| 2 | Conclusion(1166–1170):"quantified several bounds ... that we deliberately report as a **controlled negative-leaning evaluation** rather than as an improvement" | "negative-leaning" 是无定义的自我标签,读者无法核对;新版换成可核对的事实:"margin ... did not survive seed variation in our preliminary runs",并保留"controlled evaluation with discard conditions fixed in advance" |
| 3 | Conclusion 开头以 **6,448** 单独领起 | 与第 3 节"6,448 中的 5,465 来自单张坏图"冲突(既有 `audit_changes.md` §7 第 3 条已提示)。新版把 6,448 与 983 放在同一句,并列给出 |
| 4 | 导言 (4)(157–160):"the cleaner A=2 row would require an upsample that adds no information, so we report A=4 and state the factor explicitly" | A=2/A=4 的取舍是第 5 节的实现论证,写进导言会让读者以为这是主要贡献;新版只说 "attach the head to the decoder's finest feature accordingly"。细节与理由仍在 5 节(841–848 行) |
| 5 | 导言 (4)(150–153):"we verify the partition enumeration and a needed correction to the window's adjacency reading" | 这是"实现自检",不是贡献;导言里保留会让四条贡献看起来像五条。第 5 节写得更完整(657–668 行) |
| 6 | Discussion(1109):"Our measurements place several **hard** limits on the local-joint-partition idea" | "hard" 是修辞强化;改为 "Our own measurements place the limits",让后面的具体数字承担力度 |
| 7 | Discussion:旧稿把修正口径的收益写成 "understates by roughly a quarter the benefit"(912–946 行同款) | 该数来自第一轮单种子运行,现已确认种子不稳;叙事层不再引用,改为只报方向(见 §5 第 1 条) |
| 8 | 导言开头"we make three contributions and one negative result" | **保留**。它准确(3 + 1),且后文确实按此组织;不属于过度声明 |

另外两处**没有**删、但值得注意的自我限制(建议保留):

- "We do not claim that any published number is wrong"(导言 Scope 与 Discussion 首段各一次)→ 这是审计类论文的信用来源,删掉反而像在暗示"已发表数字有错"。
- "because the panoptic definition uses a strict inequality, this is a property of that implementation, not of the metric" → 是三处更正里的第 3 条,保留。

---

## 7. 两处最需要作者拍板的措辞

### (a) 方法侧披露到什么程度:是否把"复核中"写进正文

现写法定性为:**方向为正、对种子敏感、不稳定属于协议而非模块、v2 全矩阵正在重跑、若不能复现则按预注册条款报为受控评估**。这满足"如实写",代价是正文出现现在进行时的复核句("The full matrix is being re-run under a stabilised protocol ...")。

两种选择:

| 选项 | 写法 | 代价 |
|---|---|---|
| A(现稿) | "The full matrix is being re-run under a stabilised protocol ...; unless the ordering reproduces there, the module is reported under the pre-registered conditions as a controlled evaluation." | 诚实,但审稿人会问"那你们投的是什么";适合内部稿/预印本前期 |
| B(投稿版) | 换成结果句:"Under the stabilised protocol the ordering did/did not reproduce, and the module is reported accordingly." | 需要 v2 数字。v2 已在 2026-11-07 上线(LR 5e-5、100 步 warmup、per-step cosine、`pos_weight` 10),B0/A0/A2/A4/A5/A6 × 3 种子正在重跑 |

**需要作者定的是 B 的时间点与口径**:v2 若只跑部分组(例如只补 A0/A5/A6),复核范围要在句子里写明,不能笼统说 "the full matrix";若 v2 仍不稳,选 B 时要把"负结果"写实,Abstract 也要同步。

### (b) 审计的"硬度":`6,448` 与 `983` 怎么并列、以及是否保留"不说已发表数字错"

现写法:同一句里给出 6,448 与 983(后者附"once a single malformed annotation is set aside"),并且在导言与 Discussion 各保留一次"we cannot say that any published number is wrong"。

两种选择:

| 选项 | 写法 | 风险 |
|---|---|---|
| A(现稿) | 6,448 与 983 并列,保留"不指控已发表数字" | 最稳;但可能被审稿人读成"审计没有后果" |
| B | 以 983 为主、6,448 退到括注 | 更聚焦,但与 Abstract(仍以 6,448 开头)不一致,需要同步改 Abstract |

**需要作者定的是 Abstract 与 Conclusion 的统一口径**:两处现在不一致(Abstract 首句仍是 6,448 单列)。本文件按"只新建"的纪律没有动 Abstract。

次一级、可一并定的小项:Discussion 首段那句 "we did not execute the official evaluator end to end on the cohort" 是否保留。保留=更稳,但会引出"为什么不跑一遍"的问题;删掉=更简洁,但与 4.4 节 Threats 的披露不一致。**建议保留**。

---

## 8. 与 `main.tex` 其余部分的一致性风险(不改,只提示)

| # | 位置 | 现状 | 若采用本叙事需要同步 |
|---|---|---|---|
| 1 | Results 5.2(936–946) | 仍写 0.2352/0.3378、−35%/−22%,并说 "seed replicates ... are in progress" | 与新版 Discussion"不报幅度"冲突;且 v1 数字按 `结果-第一轮.md` §6.5.2 **不进终表**,该表需整体替换为 v2 结果 |
| 2 | Abstract(58–89) | 仍以 6,448 开头;没有种子方差;含 "we report the measured bounds" | 与 Conclusion 新口径、与方法侧"不声称增益"不同步 |
| 3 | Limitations(1139–1155) | 有"单数据集/染色混淆/GT 图上比较"等;缺"训练不稳属协议层"一句 | 与本叙事一致,建议补一句"pilot 训练在多种子上不稳(基线同样),v2 复核中" |
| 4 | 引言的 `\ref{fig:loop}` | 图仍在 184–197 | 替换导言时**不要连图一起删** |
| 5 | `sec:discard` | 在 1118–1133 | 替换 Discussion 时**不要连小节一起删**,否则 D3 的引用悬空 |
| 6 | `main-zh.tex` | 仍是旧口径(含 94.4% 等) | 不在本次范围;中文稿需另行处理 |

---

## 9. 字数与统计口径

| 段 | 词数 | 目标 |
|---|---|---|
| Introduction | **1091** | 900–1100 |
| Discussion | **686** | 500–700 |
| Conclusion | **198** | 150–200 |

统计口径:去掉注释行后,剔除 `\label`/`\ref`/`\citep`/`\citet` 的参数与 LaTeX 命令本身,`{,}` 还原为逗号,`---` 不计为词;英文按空白分词。若按 Word 的"字数"统计(连字符词算 1 词、数学式算词),三个数会各高 1–2%,量级不变。

---

## 10. 最短复核

```powershell
# 1) 三段能否编译(与 main.tex 同前导 + draft 避开缺图)
#    见本文件 §0 的做法;本次实测 4 页、无 error、无 overfull/underfull box
# 2) 字数
#    见 §9 口径;本次实测 1091 / 686 / 198
# 3) 确认没碰既有文件(本机未安装 git,用修改时间核对)
Get-ChildItem -LiteralPath cellseg-plan -Recurse -File |
  Where-Object { $_.LastWriteTime -gt (Get-Date '2026-11-07 11:20') } |
  Select-Object FullName,LastWriteTime
#    本次新增:paper\narrative_v1.tex、paper\narrative_notes.md
#    同时间窗内 cloud\per_stain.py、experiments\结果-第一轮.md、paper\tables_v1.tex、
#    paper\_tables_v1_check.tex、train\train.py 的改动来自其他并行任务,不是本任务所为
```

已核对:三段中不含 `first` / `novel` / `state-of-the-art` / `SOTA` 等词(全文检索为 0);不含任何方法侧 PQ 数值;所有数字均可在 `main.tex` 中逐字找到。
