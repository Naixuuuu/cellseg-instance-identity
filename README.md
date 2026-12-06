# 细胞分割基准的实例身份保持评测与侧挂分组头

> 一个从建模项目出发、最后变成"评测协议 + 方法学负结果"的研究仓库。
> 数据来源：CellBinDB（GigaScience 2025，`STOmics/cs-benchmark`，固定 commit
> `4f7e50fbfbeeb6b9169c3040419b7da63d6a0004`）。

---

## 1. 这个仓库在讲什么

三件事，按证据强度排序：

1. **评测协议（强证据）**：公开评测器的实例指标并不是在测"实例"。
   它把实例掩膜先压成二值语义图，再用 8-连通重新推导连通域，
   并且从不读取 `-instancemask.tif`。因此"模型分不分得开粘连细胞"这件事
   在进入指标之前就被丢掉了。本仓库给出源码级审计、全量实测、以及一个
   保持实例身份的修正评测器。
2. **方法学研究（中等证据）**：在修正口径下重做"语义→实例"的模块实验。
   结论是：**全量微调是最大杠杆（+0.045 PQ）**；侧挂式辅助分组头有稳定小增益
   （+0.007~+0.02）；而三个更"花哨"的机制——联合分区、闭环反馈、可学习种子头——
   **全部没有净收益**，如实作为负消融记录。
3. **工程陷阱（可复现）**：推理端漏做训练时的 ImageNet 归一化，会系统性低估
   约 0.15 PQ，并足以把真实差异压进噪声。修复前后同一批 checkpoint 的
   PQ 从 0.366 跳到 0.517。

> **运维与发布**：见 [`ops/README.md`](ops/README.md) —— 资源登记册、算力运行手册、
> 提交前的秘密扫描器（`ops/push-gate.ps1`）与三张检查清单。

---

## 2. 重要状态声明（请先读）

- **`paper/main.tex` 与两份 PDF 是草稿 v1**，其中方法实验的数字产生于
  "推理归一化修复"之前，**已被 `docs/RESULTS.md` 的数据取代**。
  引用论文中的任何实验数字前，请以 `docs/RESULTS.md` 为准。
- 论文的**评测协议部分**（第 3–4 节）不受该 bug 影响，仍然成立。
- 正在补的最后一组对照：A2FT vs B0FT 的 8 种子配对检验
  （n=6 时 +0.0074，t=2.44，p≈0.058，尚未过显著线）。

---

## 3. 核心数字

### 3.1 审计（全量，非抽样）

| 指标 | 数值 |
|---|---|
| 审计图像 | **1,044** 张 |
| 标签总数 | 107,936 |
| 受缺陷影响图像 | **232**（22.2%） |
| 被销毁的实例身份 | **6,448** |
| 其中来自单张异常图 | **5,465**（该图 5,500 个标签，中位面积 1 px） |
| 其余 | **983** 个身份 / **231** 张图 |
| 标签数 >255 的图像 | **39**（在二值入口下是潜伏缺陷） |
| 来源分组 | **88** 组 |
| 其余 1,043 张的 4-连通域 == 标签 | 成立（不存在边缘共享） |

### 3.2 修正口径下的模型结果（test 155 张，3–6 种子）

| 配置 | PQ(修正) | PQ(官方口径) | 说明 |
|---|---|---|---|
| **A2FT** 联合分区 + 全量微调 | **0.5621 ± 0.0016** | 0.4710 | 6 种子 |
| A0FT 逐对 + 全量微调 | 0.5633 ± 0.0069 | 0.4831 | 4 种子 |
| B0FT vanilla SAM2-UNet + 全量微调 | 0.5547 ± 0.0081 | 0.4516 | 6 种子 |
| U-Net（同划分/同分水岭） | 0.5366 | 0.4631 | 1 种子 |
| A2 联合分区（冻结编码器） | 0.5186 ± 0.0058 | 0.4161 | 3 种子 |
| A0 逐对（冻结编码器） | 0.5157 ± 0.0041 | 0.4098 | 3 种子 |
| B0 vanilla（冻结编码器） | 0.4987 ± 0.0085 | 0.3761 | 3 种子 |

**两条评测路径的差**：同一批预测下，官方口径比修正口径低 **0.07–0.12 PQ**，
主要压的是 RQ（识别质量），并且会**压缩方法间差异**
（本文 vs U-Net：修正口径差 0.026，官方口径只剩 0.008）。

### 3.3 负消融（全部有数据支撑）

| 尝试 | 结果 | 判定 |
|---|---|---|
| 联合分区 vs 逐对 | A2FT − A0FT = −0.0016 | 无差异 |
| 闭环反馈 | A4 < A0、A5 < A2 | 无收益 |
| 1/2 分辨率边界头 | +0.001 | 无收益 |
| 可学习种子头（中心热图） | 0.3626 | 明显更差 |
| 推理期分组算子（区域合并） | val +0.011，test 净 +0.0015 | 未兑现 |

---

## 4. 目录结构

```
.
├── cellseg-plan/
│   ├── audit/            审计脚本、修正评测器、全量审计结果（CSV/JSON）
│   │   ├── corrected_eval.py      修正评测器（保持实例身份）
│   │   ├── instance_audit.py      全量审计入口
│   │   ├── analysis_merge_accounting.py/json   6,448 个身份的确切账目
│   │   ├── gfb_module.py          分组反馈模块（含自检）
│   │   └── upstream/              上游评测器快照（固定 commit）
│   ├── train/            训练/推理/评测全套
│   │   ├── train.py               训练入口（含 B0/A0/A2/A4/A5/A6/A0F/A2S 配置）
│   │   ├── infer.py               推理（输出 sem / bnd / pair / ctr）
│   │   ├── evaluate.py            两条路径评测 + 分水岭 + 分组算子
│   │   ├── unet_baseline.py       U-Net 基线
│   │   ├── cellpose_eval.py       Cellpose 零样本基线
│   │   └── cellseg_data.py        数据管线（含逐图稳健归一化）
│   ├── cloud/            集群运行脚本（主机信息已脱敏）
│   ├── experiments/      实验记录与结果汇总
│   ├── figures/          论文图（PNG/PDF/SVG）
│   ├── paper/            论文 LaTeX（英文 main.tex、中文 main-zh-v2.tex）
│   ├── docs/             结果、复现、基础设施说明（本仓库的权威文档）
│   └── vendor/           SAM2-UNet 上游代码（Apache-2.0，见 THIRD_PARTY.md）
├── paper_figures/        早期图件
└── _sam2verify/          SAM2-UNet 复现性验证记录
```

**未随仓库分发**（见 `.gitignore`）：原始图像与实例掩膜（数据许可）、
模型权重、上游补充材料压缩包、下载分片。

---

## 5. 快速开始

```bash
# 1) 环境
conda create -n cellseg python=3.10 -y
conda activate cellseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy scipy scikit-image tifffile opencv-python-headless imagecodecs
pip install cellpose   # 可选：零样本基线

# 2) 数据（需自行从 CellBinDB / GigaScience 获取，见 docs/REPRODUCE.md）
#    解压后应有 images/*-img.tif 与 instances/*-instancemask.tif

# 3) 审计：复现 6,448 个身份被销毁的账目
python cellseg-plan/audit/instance_audit.py --data <CELLBINDB_ROOT> --out audit_out

# 4) 构建划分（来源分组隔离，seed 20260919）
python cellseg-plan/train/build_manifest.py --data <CELLBINDB_ROOT> \
    --out manifest_split.json --seed 20260919

# 5) 训练（全量微调，推荐）
python cellseg-plan/train/train.py --cfg A2 --seed 1031 --finetune-encoder \
    --bs 4 --epochs 40 --manifest manifest_split.json --out runs/A2_s1031

# 6) 推理 + 评测（两条路径一次给出）
python cellseg-plan/train/infer.py   --ckpt runs/A2_s1031/best.pth \
    --manifest manifest_split.json --split test --out pred/test
python cellseg-plan/train/evaluate.py --pred-dir pred/test \
    --manifest manifest_split.json --split test --out eval/test
```

---

## 6. 论文

- 英文：`cellseg-plan/paper/main.tex`（22 页）、`main.pdf`
- 中文：`cellseg-plan/paper/main-zh-v2.tex`、`main-zh-v2.pdf`
- 标题：**Preserving Instance Identity in Cell Segmentation:
  An Identity-Preserving Evaluation Protocol and a Closed-Loop Group-Feedback Module**

> 标题中的 "Closed-Loop Group-Feedback Module" 是草稿期的原始主张；
> 现有数据不支持闭环收益，正式投稿版会改成"侧挂分组头 + 尺度定则"。

---

## 7. 数据与许可

- **CellBinDB** 的图像与实例掩膜版权归原作者，本仓库**不重新分发**。
  获取方式见 `docs/REPRODUCE.md`，审计脚本会记录每个文件的哈希与来源。
- `vendor/` 下的 SAM2-UNet 代码为 Apache-2.0，保留原始 LICENSE。
- 本仓库自身代码建议使用 MIT（见 `LICENSE`），论文文本版权归作者。

## 8. 引用

```bibtex
@article{cellbindb2025,
  title   = {CellBinDB: a large-scale multimodal benchmark for cell segmentation},
  journal = {GigaScience},
  year    = {2025},
  doi     = {10.1093/gigascience/giaf069}
}
```

## 9. 联系

问题、复现差异或数据请求，请开 Issue。
