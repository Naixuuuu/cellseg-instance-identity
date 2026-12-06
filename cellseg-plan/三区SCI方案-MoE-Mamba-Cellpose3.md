# 三区 SCI 方案(修订版):MoE-Mamba 骨干 + Cellpose3 流场表示

> 目标:一篇**中科院三区** SCI 论文,方向 CV / 医学影像。
> 本文档自包含,可直接复制到新会话继续推进。
> **修订版依据**:gpt-6-astra 审稿意见(2026-09-18)+ 我对评测源码与原文的复核。

---

## 0. 一句话方案(修订)

在 **Cellpose3 的流场实例分割框架内**,用 **Mamba + 两级软 MoE(HoME 思路)** 替换其 U-Net 骨干,在 **CellBinDB** 上做完整验证,并补**外部数据集迁移**。

**修订后的框法(比"我做了一个更好的骨干"强得多)**:

> **可检验的问题**:在**异构标注目标**(核 vs 全细胞)与**异构染色**下,层级化 local-to-global 专家路由能否在**保持 Cellpose 流场表示**的前提下**减少 merge/split 错误**?(用 SQ/RQ 分解 + merge/split 计数验证,而不是只看总分)

---

## 1. 背景事实清单(已核实)

### CellBinDB(主数据集)
- **GigaScience 2025**,DOI `10.1093/gigascience/giaf069`,PMID 40552981,PMC12206155;bioRxiv `10.1101/2024.11.20.619750`
- 规模:**1,044 张标注图、109,083 个细胞**;WSI 裁成 **256×256 / 512×512**
- 4 染色:**DAPI、ssDNA、H&E、mIF**
- 来源:**844 张自产 Stereo-seq 图(方法节:29 种小鼠组织 + 1 种大鼠组织)+ 200 张人图(10x Genomics,5 种组织)** ← 注意"小鼠"是简化说法
- ⚠️ **混淆警告**:染色 × 来源 × 物种 × 组织 **互相混淆**;核 vs 全细胞标注目标也不同 → 任何"按染色差异"的结论都必须先处理这些混淆
- 每张图**同时**给 semantic mask 与 instance mask(TIFF)
- 论文 benchmark(Cellpose1/3、StarDist、DeepCell、MEDIAR、SAM、CellProfiler;H&E 另加 HoVerNet):
  - **Cellpose3 全数据集最优**:P 0.82 / R 0.61 / **F1 0.70 / Dice 0.72**(**零样本、全数据集口径**,不是"你的划分上的微调基线")
  - DAPI、ssDNA 好做;**H&E、mIF 显著更难**
  - 论文的论据是**定性观察**:模型"无法正确分离紧密相邻实例,出现重叠/粘连边界"
- ⚠️ **PQ 的逻辑修正**:`PQ = SQ × RQ`,而 RQ 在同匹配下近似等于检测 F1 → **`PQ ≤ F1` 是数学上预期,不能单独当作"粘连是瓶颈"的证据**。正确做法:报 **SQ / RQ 分解 + merge/split 计数 + 拥挤细胞子集表现**,逐条检验"粘连假设"
- **预处理**:H&E → 灰度化 + 反色;mIF → 反色。⚠️ 但**论文对 StarDist / HoVerNet 豁免了 H&E 预处理**(官方代码里就有分支)→ **不能对所有方法统一套一套预处理**,要按方法适配并在验证集上调
- **⚠️ 没有官方 train/val/test 划分** → 必须自划;**且应按 specimen / slide / patient 分组**,不能只做"图像级"划分(同一张 WSI 的切片会泄漏)
- 官方评测代码:**https://github.com/STOmics/cs-benchmark**(MIT,Python 3.8+)
  - 分割:`python cell_seg.py -i <in> -o <out> -m cellpose3 sam -t ss -g True`(`-t` 取 ss/he/dapi/mif)
  - 评测:`python src/eval/cell_eval_multi.py -g <gt> -d <dt> -o <out> [--multi_threshold]`
  - 命名硬约定:GT 含 `mask`、预测含 `img`,其余完全相同;`-d` 下每个方法一个子目录
  - **静默错配**:配对逻辑从 dt 反推 gt,命名错配不报错 → 必须先自检
  - `src/eval/metrics.py` 是 **DeepCell 移植**(文件头:仅限非商业学术用途)
  - ⚠️⚠️ **评测脚本必须先审计再使用**。我回看其源码确认:
    ```python
    arr_ = np.zeros(self._suitable_shape, dtype=np.uint8)   # ← 实例 ID 存 uint8
    arr = tifffile.imread(image_path, key=0)
    arr_[:h, :w] = arr
    arr_ = label(arr_, connectivity=2)
    ```
    → **超过 255 个实例的图,ID 被截断(取模)而脚本不报错**。密集细胞图完全可能超 255。
    → 另:`cutoff1=0.55` 的确切语义(是否等价 IoU 0.55,还是 `1−cutoff1` 代价阈值)**存疑**,而绘图标题写的是 `1-cutoff`(默认显示 0.45)→ **不要照标题引用阈值**
    → 处置:**写合成测试(已知 ground truth)验证评测器正确性;必要时改用自实现的等价指标;`git` 固定 commit 号**
- 数据下载:CNSA `CNP0006370`;Zenodo `14312044`;BioImage Archive(844 张);GigaDB
- 论文明确把 **3D 列为 future work**

### Cellpose3(改进对象 / 主 baseline)
- 2D 细胞**实例**分割;U-Net 骨干 + **流场 flows + cellprob** 输出,动力学聚成实例
- 在 CellBinDB 上是最强的**零样本**基线
- ⚠️ 代码与预训练权重条款需自行核实

### Mamba-HoME(创新来源)
- *Mamba Goes HoME: Hierarchical Soft Mixture-of-Experts for 3D Medical Image Segmentation*,**NeurIPS 2025**,arXiv `2507.06363`
- 代码 **https://github.com/gmum/MambaHoME**(**MIT**)
- 核心:**两级 token 路由 Soft MoE**(第一级局部组→专家,第二级跨组聚合)
- Block = **GSC + Mamba SSM + HoME + DyT**;U 形多阶段编解码(建在 **SegMamba** 之上)
- 任务是 **3D 体积语义分割**,输入/输出 `[B,C,D,H,W]`
- 依赖:**Linux + CUDA 11.6+ + `mamba-ssm` + `causal-conv1d`**、Python 3.11+、PyTorch 2.4+、MONAI 1.3+
- 训练配置:仓库示例命令是 **4 卡 DDP**、patch 128³、feature_size 48、batch 2、800 epochs、float32(**仓库示例 ≠ 论文实际硬件需求**)
- ⚠️ **GSC+Mamba+HoME 是已发表的模块组合,不是你的新组合** → 单靠"搬过来"过不了三区的新颖性线,必须靠 §2 的可检验问题 + 干预实验
- ⚠️ 输入张量的 `C` 就是通道数,**CT/MRI 本身单通道** → "为匹配范式升通道"的动机不成立

### 外部迁移数据集(有现成可比数字)
- **IEEE_TMI_2019**(H&E)、**Lizard**(结肠 H&E)
- CellBinDB 论文做过"在 CellBinDB 上微调 Cellpose1/3、MEDIAR → 在这两个数据集上评测"
- ⚠️ **但它用的是全部 CellBinDB 图像微调** → 其数字只能作为**上下文参考**,不能直接当你的 held-out 基线

### 2026 年同层级期刊落点(选刊参考,非分区依据)
Journal of Imaging(WVM-UNet、MSCF-Net)、Sensors(MGA-UNet)、Biomedical Engineering Letters(MVM-UNet)、PLoS ONE(PM-DUnet)、Frontiers in Oncology(MemSAM-2.5D)。
产品形态 = **"A 机制 + B 机制 + Mamba/Transformer + 某领域验证"**。
⚠️ 用发表年抽样选刊有 **acceptance-lag 与选择偏差**;应**按 scope 与证据要求**选,而不是追"Mamba 落点"。

### 选刊已核信息(**仍需以官方分区表复核**)
- ❌ **Computers in Biology and Medicine = 中科院一区 Top** → 超出范围
- 📌 IEEE Sensors Journal 现为中科院 **3 区**(社区来源;未被预警、混合 OA)→ 需可信的"传感/成像"叙事
- ❓ Journal of Imaging / Sensors / PLoS ONE / BSPC / Biomedical Engineering Letters 的当前分区**未核实**

### CV 大盘(仅供 motivation)
CVPR 2026:16,092 投稿 / 4,090 录用。份额:VLM+多模态 4.9%→**10.6%**、视频生成/世界模型 3.8%→**8.8%**、具身 2.9%→**6.2%**;检测/分割/跟踪 3.8%→**1.2%**。
共性:**小而专胜过大而全**、**专有数据成护城河** → 顶会热点不是三区的好赛道。

---

## 2. Claim 与卖点(修订)

**Claim**:
> 在 Cellpose3 的流场实例分割框架内,用 Mamba + 两级软 MoE 替换 U-Net 骨干;在 CellBinDB 的**四染色 × 两来源**子集上提升**实例级 F1 与 PQ**,并**用 SQ/RQ 分解证明增益来自 merge/split 减少**;在**冻结协议**的外部数据集上保持优势。

⚠️ 禁止:不要说 "improves Cellpose3's generalization"(除非跨数据集真的赢);不要把 PQ/F1 当方法新颖性(那是评测)。

| # | 卖点 | 修订要点 |
|---|---|---|
| 1 | 架构迁移(3D 语义 → 2D 流场实例) | **单靠这个不够**;必须配 §3 的干预实验 |
| 2 | **染色/形态感知路由 + 路由干预实验** | 光有占用热图不算证据;要加 **uniform / shuffled routing 干预** 与**容量匹配对照** |
| 3 | **实例级评测 + SQ/RQ + merge/split** | 这是评测严谨性,不是你比别人强的地方 |
| 4 | ~~Gabor~~ | **初期直接砍掉**;方案稳定后若仍有余力,再作为一次消融尝试 |

---

## 3. 技术方案与工程风险(修订)

**保留**:输出头(flows_y, flows_x, cellprob)、流场损失、推理动力学 → 这是"Cellpose3 改进"的前提。
**替换**:骨干卷积块 → `GSC + Mamba + HoME + DyT`。

**必须处理的工程风险**:

| 风险 | 具体表现 | 处置 |
|---|---|---|
| **接口契约** | 特征分辨率、skip 通道数、输出顺序/尺度、cellprob logits、mask 重建 | 逐项单元测试 |
| **几何一致性** | 旋转/翻转增强时 **flow 向量必须同步变换** | 写单元测试;只改损失函数名是不够的 |
| **扫描方向偏差** | 光栅展平引入方向偏置与虚假行邻接 | 对比双向/多方向扫描;**局部组必须是真正空间的**;保留高分辨率卷积 skip;测旋转一致性 |
| **显存爆炸** | 512² → **262,144 tokens**;路由张量与稠密 soft-expert 计算会主导 | **只在瓶颈/粗粒度阶段插入**;小专家数/小 slot 数;checkpointing;**实测峰值显存** |
| **训练稳定性** | 非有限值、router 熵、专家相似度 | warmup + 梯度裁剪 + 路由/SSM 敏感算子用 FP32;**全 mask 组不得产生 softmax NaN** |
| **预训练权重** | 替换块**无法继承 cyto3 权重** | **scratch-vs-scratch** 的架构对照 与 **对预训练基线的实用对照** 要分开报告 |

---

## 4. 实验矩阵(修订)

| 产出 | 内容 |
|---|---|
| **表1 主结果** | CellBinDB 全量 + 4 染色子集 × {**Cellpose3-ft**, **MEDIAR**, **HoVer-Net(H&E)**, **Cellpose4**, **cellSAM**, 一个**具名基础模型基线**, Ours} → P/R/F1/Dice/**SQ/RQ/PQ** |
| **表2 混淆控制** | 按**来源**(人 10x vs Stereo-seq)与**物种/组织**分组;明确报告混淆结构 |
| **表3 消融(核心)** | ① **容量匹配的卷积对照** ② Mamba 无 HoME ③ 平铺 vs 层级路由 ④ **uniform 路由** ⑤ **shuffled 路由** ⑥ 专家数 ⑦ 插入位置(仅瓶颈 / 多阶段) |
| **表4 误差分解** | **merge / split 计数**、**拥挤细胞子集**表现、**IoU 阈值敏感性曲线** |
| **表5 效率** | Params / FLOPs(**含自定义 SSM 算子**)/ 峰值显存 / **端到端延迟(含 flow 积分)** |
| **表6 跨域(冻结)** | CellBinDB → IEEE_TMI_2019(± Lizard);**阈值/预处理/测试集全部预先冻结** |
| 图1 | 方法框架图 |
| 图2 | 定性对比(重点 H&E / mIF) |
| 图3 | 路由分析(染色 × 专家占用)+ **干预实验效果** |
| 图4 | 失败案例(低梯度 / 细长 / 严重粘连) |

---

## 5. 协议(修订,决定数字可信度)

1. **先审计再实验**(第 0 优先):用**合成数据(已知 GT)** 验证官方评测器;确认 uint8 截断问题是否存在并规避;**固定 commit**
2. **划分**:按 **specimen / slide / patient 分组**的 image-level split;划分文件公开
3. **预处理**:按方法适配(H&E 的 StarDist/HoVer-Net 豁免灰度化+反色);在 validation 上选,**不许在 test 上调**
4. **baseline**:全部由我们在**同一划分、同一预算**下重跑;**记录预训练来源与调参预算**
5. **三设置修正**:① 零样本 **仅对预训练基线有意义**(随机初始化的新架构没有零样本)② 域内微调 = 主对比 ③ 跨域迁移(冻结协议)
6. **统计**:按图像/切片**配对**的 **cluster bootstrap 置信区间**;或 **≥5 seeds**。
   ⚠️ **不要用 n=3 的 Wilcoxon**(双侧最小 p=0.25,永远达不到 0.05);McNemar 也不是 F1/PQ 的通用检验
7. **指标**:以 **PQ 为主指标**并预先声明;**区分 image-macro 与 pooled-instance 聚合**;写清匹配阈值

---

## 6. 时间线(修订;12 周只适用于"缩减版研究")

| 周 | 任务 | 验收 |
|---|---|---|
| **W1–2** | **① 标签完整性 + 评测器审计(合成测试) ② specimen 分组划分 ③ 公开可测的评测管线** | **这三件没做完不许动架构** |
| W3–4 | 强基线复现(Cellpose3-ft / MEDIAR / 一个基础模型方法),记录预算 | 数字与论文同量级 |
| W5–7 | 骨干改造(先在瓶颈级插入)+ 一次完整训练基准测试 | 峰值显存/吞吐可接受 |
| W8–9 | 主实验(表1/表2) | — |
| W10 | 消融 + 路由干预(表3)+ 误差分解(表4)+ 效率(表5) | 路由不涨 → 砍掉,别硬写 |
| W11 | 冻结跨域实验(表6)+ 图表 + 统计 | — |
| W12+ | 写作 + 选刊 + 投稿 | 查预警名单 / APC |

---

## 7. 选刊(修订)

**原则**:按 **scope 与证据要求**匹配,而不是追"Mamba 论文落点"(有 acceptance-lag 与选择偏差)。

| 类别 | 适配理由 |
|---|---|
| **生物图像分析 / 应用成像**类 | 主题最贴,审稿人懂细胞分割 |
| **生物医学工程**类 | 接受方法+应用组合 |
| **宽口径"讲得通即可"**类 | 对新颖性要求最松 |
| ⚠️ 肿瘤/癌症类 | **没有实质癌症问题就不要投** |
| ⚠️ 传感/仪器类 | 需要可信的"传感/成像"连接,否则牵强 |

**四查**:① 最新中科院分区表(官方口径,不是中介页)② **国际期刊预警名单** ③ APC ④ **首次决定时间 ≠ 接收时间**
**备选**:毕业认定若接受会议 → ISBI / ICIP / ICPR(CCF-C)。

---

## 8. 红线清单(修订)

1. ❌ 不审计评测脚本就开始跑实验 → **最重要的新红线**
2. ❌ 用测试集调超参 → 结论作废
3. ❌ baseline 抄论文数字(其数字是零样本全量口径,与你不可比)
4. ❌ 只报 Dice 不报 PQ/SQ/RQ/merge-split
5. ❌ n=3 seeds 做 Wilcoxon
6. ❌ 把"PQ<F1"当作粘连瓶颈的证据
7. ❌ Gabor 无效还硬写(初期直接不做)
8. ⚠️ Cellpose 代码/权重条款需核实;CellBinDB `metrics.py` 为 DeepCell 移植(**仅非商业学术**)
9. ⚠️ 不投预警刊;先确认 APC 可报销
10. ⚠️ 图表 300dpi + 矢量

---

## 9. 环境与工具(已就绪)

- 本地:Python 3.14.7、matplotlib 3.11.2、numpy 2.5.3、scikit-image、scipy
- **出图流程已跑通**:gpt-6-astra 写 matplotlib 代码 → 本地渲染 PNG/PDF/SVG → 视觉自查迭代(见 `unet-figure/`、`watershed-demo/`)
- DSH:GPT 路由 `llm-pi-ai.providers.ddshub`(`openai-responses`,`defaultInput: [text,image]`);可用 `workflow` 的 `provider/model` 覆盖派子代理
- 待建:CellBinDB 划分脚本、评测管线、配对自检、评测器合成测试

---

## 10. 下一步动作(新会话直接接着做,按优先级)

1. **[P0]** 评测器审计:合成数据验证 `cell_eval_multi.py`(重点查 **uint8 截断**、cutoff 语义、PQ 索引)+ 固定 commit
2. **[P0]** specimen/slide 分组的划分脚本 + 命名配对自检 + 三设置对比模板
3. **[P1]** 复现 Cellpose3 在 CellBinDB 上的数字,确认协议正确
4. **[P1]** 读 `gmum/MambaHoME` + Cellpose3 源码 → "改哪几个文件/哪几行"清单
5. **[P2]** 核 5–8 个候选期刊的分区 / 预警 / APC / 审稿周期
6. **[P2]** **待查的邻近工作**:`SW-BiMambaNet: An Efficient and Context-Enhanced Method for Nuclei Instance Segmentation`(审查者提及,未验证)、Mamba-HoME 的 proceedings 版本 DOI

---

## 11. GPT-6 审查意见摘要与处置

| 审查意见 | 处置 |
|---|---|
| 最小缺口 = 证明"层级路由在**容量匹配**下改善实例分离" | ✅ 采纳,写入表3 |
| 光有占用热图不算证据,需 routing 干预 | ✅ 采纳(uniform / shuffled 干预) |
| 混淆:染色 × 来源 × 物种 × 标注目标 | ✅ 采纳,写入表2 与 §1 警告 |
| PQ ≤ F1 是数学预期 | ✅ 采纳,已修正 |
| cutoff1 语义存疑、**uint8 截断**、PQ 索引偏移 | ✅ 已用源码核实 uint8 问题,列为 P0 |
| n=3 Wilcoxon 无效 | ✅ 采纳,改 cluster bootstrap / ≥5 seeds |
| 零样本设置对新架构无意义 | ✅ 采纳,已修正 |
| 统一预处理会损害 RGB 基线 | ✅ 采纳(原文本身就豁免 StarDist/HoVer-Net) |
| 预训练权重无法继承,须分开报告 | ✅ 采纳 |
| 补 MEDIAR/HoVer-Net/当代基础模型基线 | ✅ 采纳(仓库已含 cellpose4/cellSAM) |
| 先砍 Gabor | ✅ 采纳 |
| 选刊不要追 Mamba 落点 | ✅ 采纳 |
| **SW-BiMambaNet 邻近工作** | ⚠️ **未验证,列为待查** |
| Mamba-HoME 的 DOI / 8×H100 硬件 | ⚠️ **未验证,不要写进论文** |
