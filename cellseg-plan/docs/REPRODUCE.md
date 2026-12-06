# 复现指南

---

## 1. 环境

```bash
conda create -n cellseg python=3.10 -y
conda activate cellseg
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy scipy scikit-image tifffile imagecodecs opencv-python-headless
pip install cellpose                 # 可选：零样本基线
```

已验证环境：torch 2.5.1+cu124，RTX 4090 / A10G（24 GB），CUDA 12.4。

中文版论文编译需要 `xelatex` + `ctex` + `xeCJK`：

```bash
tlmgr install xecjk ctex
cd cellseg-plan/paper && xelatex main-zh-v2.tex && bibtex main-zh-v2 && xelatex main-zh-v2.tex && xelatex main-zh-v2.tex
```

---

## 2. 数据

数据**不随仓库分发**（许可原因）。获取方式：

1. 论文：*CellBinDB: a large-scale multimodal benchmark for cell segmentation*，
   GigaScience 2025，doi `10.1093/gigascience/giaf069`；
2. 代码与清单：`https://github.com/STOmics/cs-benchmark`
   （**使用固定 commit `4f7e50fbfbeeb6b9169c3040419b7da63d6a0004`**，
   上游后续提交可能已改动评测器）；
3. 按上游 README 下载数据，解压后目录应包含：
   ```
   <ROOT>/images/*-img.tif
   <ROOT>/instances/*-instancemask.tif
   ```
4. `audit/instance_audit.py` 会为每个文件生成 sha256 与来源记录
   （`audit/fetch_ledger.jsonl`），可用于核对版本。

> 注意：实例掩膜使用 LZW 压缩，**必须安装 `imagecodecs`**，否则 `tifffile` 读取失败。

---

## 3. 构建划分（来源分组隔离）

```bash
python cellseg-plan/train/build_manifest.py \
    --data <ROOT> --out manifest_split.json --seed 20260919
```

预期：train 688 图 / 61 组，val 201 / 13，test 155 / 14；
sha256 前缀 `f7229e9f…`。**划分必须按来源分组隔离**，不能按图像随机切分
（同来源的相邻切片会造成泄漏）。

若上游 `build_manifest` 因接口变动报 `_score() missing ... stain_weight`，
可直接用 `cellseg-plan/cloud/make_split.py` 生成同样的划分。

---

## 4. 训练

```bash
# 推荐：全量微调（216.5 M 全部可训，bs 4）
python cellseg-plan/train/train.py --cfg A2 --seed 1031 --finetune-encoder \
    --bs 4 --epochs 40 --manifest manifest_split.json --out runs/A2_s1031 --workers 6

# 对照：冻结编码器（只训 4.5 M）
python cellseg-plan/train/train.py --cfg B0 --seed 1031 \
    --bs 8 --epochs 40 --manifest manifest_split.json --out runs/B0_s1031 --workers 8
```

配置（`train.py` 的 `CFG`）：

| 名称 | 含义 |
|---|---|
| `B0` | vanilla SAM2-UNet（无侧支路） |
| `A0` | 逐对（edge）头 + 边界辅助 |
| `A2` | 联合分区（partition）头 + 边界辅助 |
| `A4` / `A5` | edge / partition + 闭环反馈 |
| `A6` | A5 + 重叠窗口一致性 |
| `A0F` | edge + 1/2 分辨率边界头 |
| `A2S` / `A0S` | 加可学习种子头（中心热图） |

关键默认值：lr 5e-5、warmup 100 步、per-step cosine、EMA 0.999、
边界正权重 10、输入 352×352。

**显存**：全量微调 bs 4 约 9 GB；冻结编码器 bs 8 约 7 GB。

---

## 5. 推理与评测

```bash
python cellseg-plan/train/infer.py --ckpt runs/A2_s1031/best.pth \
    --manifest manifest_split.json --split test --out pred/A2_s1031

python cellseg-plan/train/evaluate.py --pred-dir pred/A2_s1031 \
    --manifest manifest_split.json --split test --out eval/A2_s1031
```

`infer.py` 输出 `sem`（语义）、`bnd`（边界）、`pair`（6 通道同组概率）、
`ctr`（种子热图，仅 A2S/A0S）。

`evaluate.py` 一次给出**两条路径**（修正 / 官方）以及 merge/split 事件数。

可选参数：

| 参数 | 作用 |
|---|---|
| `--seed-mode distance\|boundary\|center` | 分水岭种子来源 |
| `--elev dist\|bnd\|dist_bnd` | 分水岭地形 |
| `--min-distance N` | 种子间距（默认 3；FT 模型在 test 上 3 最优） |
| `--merge-thr T` | >0 启用推理期分组算子（区域合并） |

> **务必确认 `infer.py` 中做了 ImageNet 归一化**（`(x - mean) / std`）。
> 漏掉这一步会让 PQ 系统性低估约 0.15，是本项目踩过的最大的坑。

---

## 6. 判读结果时的注意事项

1. **两条口径都要看**：只报修正口径会被质疑"自创指标"，只报官方口径则丢失实例信息；
2. **配对同种子比较**：不同种子的绝对差会被初始化噪声淹没；
3. **checkpoint 溯源**：同一 tag 在不同协议下会覆盖，checkpoint 内的
   `args` 字段记录 `epochs / lr / ema / finetune_encoder`，用它判定属于哪一版协议；
4. **阈值只在 val 上选**，选完一次性用于 test；
5. 冻结编码器协议会**压缩模块差异**，比较模块时应使用全量微调。

---

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `imagecodecs` 缺失 / LZW 解码失败 | 未安装 `imagecodecs` | `pip install imagecodecs` |
| PQ 异常低（~0.37） | 推理漏做归一化 | 检查 `infer.py` 的 mean/std |
| `IndexError: rows[0]` | 预测目录为空（推理失败） | 先跑 `infer.py` 并检查日志 |
| `CUDA out of memory` | 全量微调 bs 过大 | 降到 bs 2–4，或开 gradient checkpointing |
| 中文论文编译失败 | 缺 `xeCJK` | `tlmgr install xecjk` |
