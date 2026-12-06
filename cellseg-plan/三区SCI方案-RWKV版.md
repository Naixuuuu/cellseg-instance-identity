# 三区 SCI 方案(RWKV 版)· 可执行整合稿

> 目标:一篇**中科院三区** SCI 论文 · 方向 CV / 医学影像
> 结构:**核心路径(带决策门)+ 可选分支(可砍)+ 工程要点 + 宽松版严谨性要求**
> 本文档 = gpt-6-astra 整合稿 + 我方已核实事实。可直接复制到新会话。

---

## 0. 一句话方案

保留 **Cellpose3 的流场实例分割表示**(flows + cellprob 输出头、流场损失、动力学聚实例),把它的 U-Net 骨干换成 **Vision-RWKV 骨干**,并在**最后一个粗粒度阶段**把 RWKV 的 **channel-mixing 分支升级为两级软专家路由**。

**卖点不是"我用了 RWKV",而是**:RWKV 的 channel-mixing 本身就是逐 token 门控 → 把它升级成稀疏两级专家路由,是**架构上自洽的改动**;然后证明这种路由对**流场预测/实例恢复**真的有用。

---

## 1. gpt-6 的裁定:RWKV 换掉 Mamba 值不值?

> **科学上中性;如果 Mamba 原型已经跑通,操作上略差一点。**

| 维度 | 结论 |
|---|---|
| **工程** | Vision-RWKV 提供现成的视觉算子(含 CUDA kernel)→ **不用碰 `mamba-ssm` 编译**,这是实打实的省事。但适配特征层级、解码器、Cellpose 接口仍需工作量。**建议:保留能跑的 Mamba 管线,直到 RWKV 通过集成测试** |
| **新颖性** | 已有 RWKV-UNet(arXiv 2501.08458)、Zig-RiR(IEEE TMI 2025)→ **"RWKV 替换 U-Net" 不是贡献**。贡献必须是**路由设计 + 它对流场预测的价值** |
| **计算** | ⚠️ **稠密软 MoE 会计算所有专家** → **不自动省算力**。别写"比 Mamba/Cellpose 更快更省显存",除非你实测出来 |
| **可行性** | 12 周内产出**可投稿**的手稿是可能的(靠严格的门控);但接收和具体分区**不能保证** |

---

## 2. 题目与 claim

**题目**:*Hierarchical Soft Expert Routing in a Vision-RWKV Backbone for Flow-Based Cell Instance Segmentation*

**待检验的 claim**:
> **图像级上下文路由 + 局部 token 路由**,在**同等规模的稠密骨干**与**平铺路由**之上,改善跨异构染色下的**实例恢复**;同时保留 Cellpose3 的流场表示与动力学。

⚠️ 注意 gpt-6 提的一个**关键技术反驳点**:两级软路由(2 组 × 2 专家)在数学上**可以表达与平铺 4 专家相同的分布** → 所以差异在于**条件化方式(池化 vs 局部)与归纳偏置**,**不是"更强的表达能力"**。你的消融必须对比**条件化**,不能只对比参数量。

---

## 3. 核心路径(按顺序 + 每阶段一道决策门)

### W1–2 先把数据和评测做成"可信的"
- 按 **specimen/slide 分组**划 ~70/15/15;发布图像 ID 与分组规则
- 若拿不到 specimen 元数据 → 用最强的采集标识 + 近重复检测分组,**并披露残余泄漏风险,同时放弃"跨标本泛化"的说法**
- **审计 uint8 问题**:匹配与保存全程保留整数实例标签;用固定测试用例验证(完全相同掩膜 / 空图 / 分裂合并 / 标签置换 / **>255 个对象**)
- 🚦**门**:若修正后的评测与独立实现**在测试用例上不一致** → 先解决,**不要开始训练**;在对齐前不要和已发表表格比数字

### W2–3 锁定 Cellpose 契约与基线预算
- 固定 Cellpose3 版本,用**原生骨干**复现训练/推理;分别跑 **scratch 训练** 与 **官方预训练权重的实用微调**
- 固定通道映射、归一化、尺度策略、增强、flow 目标生成、损失、实例恢复;**恢复类预处理单独记录**
- 🚦**门**:若原生基线**连一个极小子集都过拟合不了**(或恢复不出合理实例)→ **先查标签/flow,别碰 RWKV**

### W3–4 搭最小的 RWKV(U 不含 MoE)
- 卷积 stem + 适度 Vision-RWKV 特征处理 + 轻量 skip 解码器;**保留全分辨率双通道 flow 与 cellprob 输出**
- 对比 **scratch RWKV vs scratch 原生 Cellpose**(同数据管线、同样小的调参预算);记录端到端时间与峰值显存
- 🚦**门**:一周内集成不稳定 → 减宽/减深并 **WKV 用 FP32**;仍不稳 → **放弃 RWKV 分支**。若 PQ 落后 **>0.02**,允许**修一次解码器分辨率**,然后停

### W5–7 检验贡献本身(不要堆模块)
- 在**一个粗粒度阶段**:替换**一个 channel-mixing 分支**为**4 个 channel-mixing 专家**的加权和,外层残差与 spatial mixing 不动
- 权重形式:`w_{g,e}(x) = p(g | pool(X)) · p(e | g, x)`(先**组级池化条件**,再**组内局部条件**)
- **最小 scratch 矩阵**:① 原生 Cellpose ② 稠密 RWKV ③ **加宽到参数量匹配**的稠密 RWKV ④ 平铺 4 专家 ⑤ 两级 4 专家
- 平铺与两级**必须用相同的专家体和插入位置**;两者都报**实际参数量与运行时间**(参数匹配 ≠ 计算匹配)
- 🚦**实用门(不是统计阈值,是决策规则)**:相对**加宽稠密**与**平铺路由**都要 **≥0.01 验证集 PQ 提升**,同时 H&E 与 mIF 的 F1 **下降不超过 0.02**
- **门没过且一轮路由修正无效 → 放弃"层级"卖点,别用更多模块去救**

### W8–9 确认 + 迁移
- 层级模型与最强稠密/平铺对照 **跑 3 个种子**;**只用验证集选 checkpoint**,再评**锁定的测试集**
- **只迁一个**外部 H&E 数据集(IEEE_TMI_2019 或 Lizard,按可获取性与标注兼容性选),baseline 在**同图、同评测器**上重跑
- 🚦**门**:迁移变差 → 如实报告并**收回泛化说法**;若标注目标不兼容 → **放弃该数据集,不要偷偷改任务定义**

### W10–12 冻结、分析、写作
- 报:pooled 实例 F1/PQ、**按染色分组**、Dice 作次要、种子波动、代表性失败案例、**含动力学的实测推理开销**
- 🚦**门**:若确认的增益反转或小于种子波动 → **如实写"不确定"**,并重新评估是否可投

---

## 4. 可选分支(有余力才做;落后就先砍)

**第一个可选**:**加一组匹配的 Mamba 对照**(尤其你之前的 Mamba 实现已经能跑的话)。否则就**只把 RWKV 写成设计选择,不声称优于 Mamba**。

**其次可选**:第二个外部数据集 / 预训练 RWKV 的实用对比 / 重复一次分组划分。

**砍的顺序(从上往下砍)**:
1. 频域模块(Gabor)—— **最先砍**
2. top-k 稀疏派发、额外专家数、花哨的路由可视化
3. 第二个外部数据集、大量超参搜索
4. ⛔ **绝不砍**:评测正确性检查、容量控制、平铺 vs 层级对照

---

## 5. RWKV 工程要点

- **起点**:[OpenGVLab/Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV),**固定 commit**;用它的小模型 block,**不要**整包导入某个分割框架
- **2D 行为**:token 还原成特征图之前**保留 Q-Shift 与双向 WKV**;维持空间顺序、padding 掩码、位置编码插值(算子细节见 Vision-RWKV 论文,arXiv 2403.02308 —— **该 id 由审查给出,用前点开确认**)
- **数值稳定**:保留原实现的归一化/重缩放保护;**两种图像尺寸都验证前向与反向的有限性**;**WKV 累加先用 FP32**,其余混合精度,加梯度裁剪
- 仓库 README 里的 `cuda_new` 是"去掉硬编码 `T_MAX`"的版本 → **要验证它与所选 block、PyTorch/CUDA 版本兼容,不要当 drop-in**
- **插入位置**:最后一个粗粒度 RWKV 阶段,替换**一个 channel-mixing 分支**;保留其外层残差
- ⚠️ RWKV 的 receptance 门控**不等于**现成的专家路由器;**初期让所有专家都激活**,只在监控到路由塌缩时才加很小的利用率惩罚
- **流场移植的坑**:解码器 stride 与细粒度信息丢失;**flow 轴序/符号搞反**;目标缩放不一致;**把 cellprob logits 当概率**;**翻转/旋转/缩放时 flow 向量没同步变换**
- 保留 Cellpose 的目标/损失约定与动力学;显式适配网络返回签名。**先在一个极小子集上验证整条通路**,别只看 loss 在降

---

## 6. 严谨性:必须 vs 可放松(诚实版)

| 必须(与分区无关) | 可放松 |
|---|---|
| 无泄漏划分 | 五折交叉验证 → **不必** |
| **经整数安全验证的评测** | 十个种子 → **不必**(3 个够做稳定性说明) |
| 匹配的预处理 | 等量预训练语料 → **不必**(把 scratch 因果对比与预训练实用对比**分开报**) |
| **scratch vs scratch 的架构对比** | 两个外部数据集 → **一个即可** |
| 实用的预训练 Cellpose 基线 | 穷举所有竞争对手 → **不必** |
| **容量控制** | |
| **平铺 vs 层级路由** | |

**额外要点**:
- 已发表的 Cellpose3 F1 0.70 / Dice 0.72 是**不同的零样本协议**下的背景数字,**不是你的监督测试目标**
- 3 个种子只能做**稳定性说明**;**n=3 的双侧 Wilcoxon 无法达到 p<0.05** → 报**种子结果与效应量**;有余力再对**留出的 specimen/slide 组**做 cluster bootstrap
- **路由解释**:只在**染色×来源分层内样本足够**时做;分层不重叠 → **放弃生物学/染色特化说法**,别硬套一个不可识别的解释
- **机制**:`PQ = SQ × RQ` → **PQ 低于 F1 不能诊断粘连失败**;要主张"改善了分离",必须**预先定义好的 merge/split 分析**;否则**放弃这个机制说法**
- 术语:外部评测叫 **"transfer without target adaptation"**;未经训练的网**不叫零样本**;"未查到先例"是**临时的检索结论**

---

## 7. 12 周最可能出问题的三件事

| # | 风险 | 缓解 | 放弃触发器 |
|---|---|---|---|
| 1 | **CUDA/精度集成吃掉整个排期** | 一套固定环境 + 小 block + FP32 WKV | **W4 稳定性门**未过就弃 RWKV |
| 2 | **小细胞在粗特征里消失** | 浅层高分辨率 skip + 全分辨率 flow 解码器 | 单次分辨率修正后仍差 **>0.02 PQ** → 停止扩张架构 |
| 3 | **MoE 只学到 nuisance 线索 / 只增加容量** | 小专家 + 利用率监控 + **加宽稠密/平铺对照** | **W7 门未过或跨种子反转** → 放弃层级卖点 |

---

## 8. Limitations 段落(可直接改用)

> This study evaluates a compact model under limited compute and a single constructed CellBinDB split. Stain, acquisition source, species and tissue are partially confounded, so routing patterns cannot establish biological specialization. Scratch comparisons isolate architecture more closely than comparisons involving different pretrained models, but do not eliminate optimization differences. Three seeds and one external dataset provide limited robustness evidence. Hierarchical soft routing increases computation, and any benefits depend on the evaluated annotation conventions, image scales and instance-recovery settings.

---

## 9. 已核实事实(供新会话直接引用,不必重查)

### CellBinDB(GigaScience 2025,doi 10.1093/gigascience/giaf069)
1,044 张 256²/512² 图、109,083 个细胞;4 染色(DAPI/ssDNA/H&E/mIF);**844 张自产 Stereo-seq(方法节:29 小鼠组织 + 1 大鼠组织)+ 200 张人 10x Genomics**;每图**同时**有 semantic 与 instance 掩膜;无官方划分;官方评测 `github.com/STOmics/cs-benchmark`;
**⚠️ 评测器缺陷(我回看源码确认)**:`arr_ = np.zeros(..., dtype=np.uint8)` → **>255 个实例的图,ID 被截断且不报错**;
`metrics.py` 是 DeepCell 移植(**仅非商业学术**);`cutoff1=0.55` 语义存疑且绘图标题写 `1-cutoff` 有歧义;
预处理:H&E 灰度化+反色、mIF 反色,但**原论文豁免 StarDist/HoVer-Net**;
论文自己的迁移实验用**全部** ImageNet…更正:**用全部 CellBinDB 图像**微调后测 IEEE_TMI_2019 / Lizard。

### RWKV 在分割领域的先例(**都需你自行再核一遍**)
- **Vision-RWKV**(ICLR 2025 Spotlight,OpenGVLab/Vision-RWKV,开源)→ 2D 适配的起点
- **RWKV-UNet**(arXiv 2501.08458)→ "RWKV+UNet" 不新
- **Zig-RiR**(IEEE TMI 2025,被引 25)→ RWKV 分割线已上顶刊
- **"Mamba or RWKV"**(arXiv 2406.19369)→ 审稿人会问"为什么不用 Mamba"
- **HFE-RWKV**(IEEE 2025)→ 频域模块在 RWKV 分割已有先例
- **未查到**"层级软 MoE + RWKV + 流场细胞实例分割"的先例 → 但**这是临时检索结论,不是定论**
- 待查:审查者提过的 **SW-BiMambaNet**(核实例分割 + Mamba)

---

## 10. 下一步(P0,新会话直接开工)

1. **评测器审计**:合成用例(相同掩膜/空图/分裂合并/标签置换/**>255 对象**)验证 `cell_eval_multi.py`;必要时自实现等价指标;**固定 commit**
2. **specimen/slide 分组划分脚本** + `-mask`/`-img` 配对自检 + 三设置对比模板
3. 复现 Cellpose3 原生基线(scratch + 预训练微调),确认协议
4. clone Vision-RWKV 并**在一张 512² 图上跑通前向/反向 + 峰值显存**(这是 W3–4 门的预演)
5. 核 5–8 个候选期刊的分区 / 预警 / APC / 审稿周期

---

## 11. 一句话总结

> **RWKV 不解决新颖性问题,但它给了一个自洽的路由插入点,并且省掉 mamba-ssm 的编译麻烦。**
> 你的论文成败不在"用 RWKV 还是 Mamba",而在 **W5–7 那道门**:层级路由在**容量匹配 + 平铺对照**下能不能真的带来 ≥0.01 PQ。过了就写,过不了就砍掉层级卖点换别的贡献,别硬写。
