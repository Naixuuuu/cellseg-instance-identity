# 完整方案(路线一 + 选项 a)· 语义分割 + 固定后处理 + 三模块框架

> 目标:一篇**中科院三区** SCI 论文 · CV / 医学影像
> 路线:**拼装型应用论文** —— 现成强 encoder + 三个数据驱动的模块 + **全量微调** + 语义分割 + **统一分水岭后处理** + 多数据集验证
> 版本:**v1 草稿**(gpt-6 审查意见待并入 → v2)

---

## 1. 一句话方案

以 **SAM2-UNet 式强 encoder + U-Net 解码器**为骨干做**细胞语义分割**,配**三个各有数据动机的模块**,实例由**在验证集上固定参数的统一分水岭**恢复;在 **CellBinDB(4 染色)** 主实验 + 一个外部数据集迁移,用**官方实例级指标(P/R/F1/Dice/PQ)**与**语义指标(Dice/IoU)**双层评测。

**题目形态**:`Xxx-Net: Frequency-, Stain- and Boundary-Aware Semantic Segmentation with Fixed Watershed for Multi-Stain Cell Instance Recovery`

**Claim(待检验)**:
> 在**统一且固定的实例恢复后处理**下,针对 CellBinDB 实测的**梯度敏感性、染色异构、粘连边界**三个难点分别设计的三个模块,能在**四染色子集**上同时提升**语义 Dice 与实例级 PQ/F1**;增益在低梯度与 mIF/H&E 子集上最明显。

---

## 2. 任务形式:选项 (a) 的完整说明

### 2.1 为什么 (a) 可行
- CellBinDB **每张图同时提供 semantic mask 与 instance mask** → 训练用语义掩膜,**评测用实例掩膜**,两层各司其职
- 官方评测脚本本来就按**实例口径**算 P/R/F1/Dice/PQ → 你的语义模型 + 后处理可以直接进同一张表
- 好处:不用改 Cellpose 代码库,工程风险低,单人 9–11 周可完成

### 2.2 流程(全文统一,所有方法一致)

```
原图 → [预处理: H&E 灰度+反色 / mIF 反色 / 荧光原图]
     → 语义分割网络(我们的 M1+M2+M3 / 基线)
     → 语义概率图 → 二值前景掩膜(阈值固定)
     → 距离变换 → 局部极大 markers → 分水岭
     → 实例标签图 → 官方评测(P/R/F1/Dice/PQ)
```

### 2.3 ⚠️ 选项 (a) 的致命风险:**后处理可能抢走全部功劳**

如果实例指标大部分来自分水岭而不是网络,审稿人会直接问:"**你的贡献是分割网络还是分水岭?**"

**必须用三件事堵住**:
1. **后处理消融**:同一网络,分水岭 on/off、不同 marker 策略 → 量化后处理贡献
2. **统一后处理对照**:`U-Net + 同一分水岭` 与 `Ours + 同一分水岭` → 证明增益来自网络
3. **参数敏感性**:`min_distance`、阈值扫描曲线 → 证明结论不依赖后处理调参

> 这三件事是**选项 (a) 的入场券**,不是可选项。

---

## 3. 骨干与三个模块

### 3.0 骨干
**首选 SAM2-UNet 式**(SAM2 编码器 + U-Net 解码器,有公开实现,2026 年被引 85);备选 DINOv2 编码器。
**全量微调**(不是冻结 + PEFT)—— 依据:ICML 2026 Workshop 的 no-go 结果显示,冻结骨干 + PEFT 在细胞分割上的增益只有约 1 个点,天花板在骨干表示本身。
建议从 SAM2-tiny/small 起步(24GB 单卡友好),512² 或 256² 训练;必要时梯度检查点。

### M1 高频增强支路(High-Frequency Enhancement)
| 项 | 内容 |
|---|---|
| 动机 | CellBinDB 实测:**F1 与 Sobel 梯度幅值正相关**;高斯模糊降梯度 → 全模型掉点(论文 Fig.5 + 模拟实验) |
| 实现 | 并行支路:**固定 Gabor 滤波器组**(多尺度 × 多朝向)卷积 → 与原特征**门控融合**(1×1 conv + sigmoid)。固定核初始化 → **新增可学习参数≈0** |
| 消融 | 去掉整条支路;换基(Gabor / 小波 / LoG);融合方式(相加 vs 门控) |
| 预期证据 | **按梯度三分位分组报告 F1**:低梯度子集提升最大 → 呼应论文发现 |
| 邻居 | WVM-UNet(小波)、MGA-UNet(frequency-aware)、LFU-Net(频率感知)、HFE-RWKV → **组件级贡献** |

### M2 染色条件调制(Stain-Conditional Modulation)
| 项 | 内容 |
|---|---|
| 动机 | 4 染色成像物理差异极大:DAPI/ssDNA 核荧光亮、H&E 明场需灰度+反色、**mIF 为膜染且细胞内暗(极性相反)**;论文实测 H&E/mIF 最难 |
| 实现 | 轻量**染色分类辅助头**(4 类)→ embedding → 对编码器/解码器中间层做 **FiLM(γ,β)** 调制 |
| 独有实验 | **CellBinDB 标注自带染色标签** → 做"真标签条件 vs 预测标签条件"对照,量化条件化价值(别人不易复制的设计) |
| 消融 | 无调制 / 统一归一化 / 真标签 vs 预测标签 / 调制插入位置(仅编码器 / 仅解码器 / 两者) |
| 邻居 | 3SGAN(PMID 41827725)、MSCF-Net(PMID 42148301)—— 他们做**预处理级归一化或生成**,你做**网络内条件调制**,文中必须明确区分 |

### M3 边界感知实例头(Boundary/Distance-Aware)
| 项 | 内容 |
|---|---|
| 动机 | 粘连实例的边界分离是实例级误差主因(需用 **merge/split 计数 + SQ/RQ 分解**证明,不能只说 PQ<F1) |
| 实现 | 辅助头预测**边界图或距离变换**;边界加权损失;**用边界预测修正分水岭 markers**(边界像素抑制后再做距离变换 → 减弱粘连桥) |
| 消融 | 去掉辅助头 / 边界表示(边界图 vs 距离图 vs 梯度图)/ 是否用边界修正 markers |
| 必报 | **merge / split 计数变化** + SQ/RQ 分解 |
| ⚠️ 撞车 | 2026 已有《BOUNDARY-AWARE INSTANCE SEGMENTATION IN MICROSCOPY IMAGING》(PMID 42488353)→ **不能当头条卖点**,须正面引用并说明差异 |

---

## 4. 数据与评测协议

1. **先修评测坑**:官方 `cell_eval_multi.py` 用 `np.zeros(..., dtype=np.uint8)` 存实例 ID → **>255 实例的图 ID 被截断且不报错**。用合成用例(相同掩膜 / 空图 / 分裂合并 / 标签置换 / >255 对象)验证,必要时自实现等价指标;**固定 commit**
2. **划分**:按 **specimen / slide 分组**(不是图像级),~70/15/15;公开图像 ID 与分组规则;同一 WSI 不跨集合
3. **预处理**:H&E 灰度+反色;mIF 反色;荧光(DAPI/ssDNA)原图。**所有方法一致**,但按原论文对特定方法(HoVerNet/StarDist 类)保留其官方预处理并在文中说明
4. **后处理**:分水岭参数(阈值、`min_distance`)**在验证集上一次性固定**,所有方法共用;并做参数敏感性
5. **基线**:全部**自己重跑**在同划分、同预算下;记录预训练来源与调参预算
6. **统计**:按 **slide/specimen 配对 cluster bootstrap** 置信区间;主对比 3 个种子报 mean±std。**不要用 n=3 的 Wilcoxon**(双侧最小 p=0.25)
7. **指标**:以 **PQ 为预设主指标**;分层报告;**区分 image-macro 与 pooled-instance 聚合**;写清匹配阈值(`cutoff1` 语义存疑,别照绘图标题写)

---

## 5. 实验矩阵(表/图清单 + 预算)

| 产出 | 内容 |
|---|---|
| **表1 主结果** | CellBinDB 全量 + 4 染色 × {U-Net + 同后处理、**SAM2-UNet + 同后处理**、**cellpose4**、**cellSAM**、Cellpose3、Ours} → P/R/F1/Dice/**PQ** |
| **表2 语义层** | 语义 Dice / IoU(仅语义方法可比)→ 证明网络本身变强,而非只有后处理 |
| **表3 消融** | A0 基线 → A1 +M1 → A2 +M2 → A3 +M3 → A4 完整;A5/A6 两个关键变体(**共 7 次训练**) |
| **表4 后处理消融** | 分水岭 on/off、marker 策略(局部极大 / 距离图 h-maxima / 边界修正)、参数扫描 → **选项 (a) 的入场券** |
| **表5 误差分解** | **merge / split 计数**、SQ/RQ、拥挤子集表现、IoU 阈值敏感性 |
| **表6 效率** | Params / FLOPs / 峰值显存 / 延迟(**含后处理耗时**) |
| **表7 跨域** | CellBinDB → IEEE_TMI_2019 或 Lizard(冻结协议、同评测器) |
| **图1** | 框架图 |
| **图2** | 定性对比(H&E、mIF 为重点) |
| **图3** | **梯度分层 F1**(M1 证据)+ 染色分层(M2 证据) |
| **图4** | 边界辅助头可视化 + markers 修正前后对比(M3 证据) |
| **图5** | 失败案例(严重粘连 / 低梯度 / 细长细胞) |

**预算**:主表方法 ×1 种子;Ours 与最强基线 ×3 种子;消融 ×1 种子并说明。

---

## 6. 时间线(9–11 周)

| 周 | 任务 | 硬门 |
|---|---|---|
| W1 | 数据下载 + **修评测坑** + specimen 分组划分 + 官方评测跑通 | 评测与自实现不一致 → 不许往下 |
| W2 | 复现 U-Net / SAM2-UNet / **cellpose4 / cellSAM** 基线 | 找出最强基线,别等投稿前才发 |
| W3 | 打通"语义 + 固定后处理 → 实例指标"全链路 + **后处理消融** | 后处理贡献过大 → 调整设计或改变 claim |
| W4–5 | **M1** 实现 + 消融 + 梯度分层分析 | 无效 → 砍 |
| W5–6 | **M2** 实现 + 消融(含真/预测标签对照) | 无效 → 砍 |
| W7–8 | **M3** 实现 + markers 修正 + merge/split 分析 | 无效 → 砍成双模块 |
| W9 | 完整模型 + 3 种子 + 效率表 + 跨域 | — |
| W10–11 | 图表 + 写作 + 选刊投稿 | 查预警名单 / APC |

---

## 7. 风险与处置

| 风险 | 触发信号 | 处置 |
|---|---|---|
| **后处理抢功** | 分水岭 on/off 差异 >> 模块增益 | 强化表2(语义层证据);把 claim 从"实例恢复"下调为"语义质量 + 可控分离" |
| **M3 无效** | PQ 提升 < 种子波动 | 砍成双模块;M3 降级为 failure analysis |
| **参数量膨胀** | Params/FLOPs 远超基线 | M1 用零参数固定核;M2 用轻量 FiLM;必要时把 M1 并入解码器 |
| **基线选弱** | 审稿人指出没比 cellpose4/cellSAM | W2 就锁定最强基线 |
| **染色×来源×物种混淆** | 想做"染色特化"结论 | 只在分层样本足够时做;否则只描述路由/调制偏好,不做生物学解释 |

---

## 8. 论文大纲(章节 + 表图分配)

1. **Introduction**:CellBinDB 三个实测难点 → 三条动机 → 三个模块(逐一对应);明确"统一后处理"是为公平比较
2. **Related Work**:细胞/核分割;线性复杂度与基础模型编码器;频率域方法;染色归一化 vs 条件调制;边界感知实例分割(**含 PMID 42488353**)
3. **Method**:骨干;M1/M2/M3;统一的语义→实例恢复流程(写清分水岭参数固定策略)
4. **Experiments**:表1–表7;图1–图5
5. **Discussion**:后处理贡献的界定;混淆限制;失败模式
6. **Limitations**:见 §9
7. **Conclusion**

## 9. Limitations 段落(可直接改用)

> This study evaluates semantic segmentation with a single fixed watershed-based instance recovery pipeline under limited compute and one constructed CellBinDB split. Part of the instance-level performance therefore depends on post-processing, which we quantify explicitly rather than attribute to the network. Stain, acquisition source, species and tissue are partially confounded, so observed per-stain differences cannot be interpreted as biological specialization. Comparisons among models with different pretraining differ in optimization as well as architecture. Three seeds and one external dataset provide limited evidence of robustness.

---

## 10. 选刊(需自查)

- ❌ Computers in Biology and Medicine = 中科院一区 Top → 超范围
- 📌 IEEE Sensors Journal 现为中科院 3 区(社区来源)
- ❓ Journal of Imaging / Sensors / PLoS ONE / BSPC / Biomedical Engineering Letters 分区**未核实**
- **四查**:最新分区表 / **国际期刊预警名单** / APC / 首次决定时间 ≠ 接收时间
- 同类论文 2026 落点:Journal of Imaging、Sensors、Biomedical Engineering Letters、PLoS ONE 等

---

## 11. 已核实事实附录

**CellBinDB**(*GigaScience* 2025,doi 10.1093/gigascience/giaf069):1,044 张 256²/512²、109,083 细胞、4 染色、**844 张自产 Stereo-seq(29 小鼠 + 1 大鼠组织)+ 200 张人 10x Genomics**、每图含 semantic + instance 掩膜、**无官方划分**。
论文实测:Cellpose3 零样本最优(F1 0.70 / Dice 0.72);H&E、mIF 最难;**F1 与 Sobel 梯度正相关**(模糊模拟验证)。
官方代码:`github.com/STOmics/cs-benchmark`(**已含 cellpose4 / cellSAM / cellbin**,共 11 方法);**评测器 uint8 截断缺陷**;`metrics.py` 为 DeepCell 移植(**仅非商业学术**)。

**邻居工作(必引)**:BOUNDARY-AWARE INSTANCE SEGMENTATION IN MICROSCOPY IMAGING(2026, PMID 42488353);3SGAN(PMID 41827725);MSCF-Net(PMID 42148301);《Microscopy Cell Segmentation: Review and Benchmarking of Task-Specific and Foundation Models》(2026, PMID 42506143, related work 必读);SAM2-UNet(Visual Intelligence 2026,被引 85);ICML 2026 Workshop PEFT no-go。

---

## 12. 新会话 P0

1. 修评测(uint8 合成用例 + 固定 commit)
2. specimen 分组划分脚本 + `-mask`/`-img` 配对自检
3. 拉齐基线:U-Net / SAM2-UNet / cellpose4 / cellSAM,**确认谁最强**
4. 打通"语义 + 固定后处理 → 实例指标" + **后处理消融**(选项 (a) 的入场券)
5. 实现 M1(最便宜、最呼应数据发现)
6. 核 5–8 个候选期刊的分区 / 预警 / APC
