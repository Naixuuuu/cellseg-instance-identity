# 第三方组件与许可证清单

> 本文件只记录**事实**(组件、来源、许可证原文位置),不代表本项目自身的许可证选择。
> **本项目自身的 LICENSE 尚未确定,需作者拍板后再加。**
>
> 最后核对:2026-11-07。所有许可证均取自对应仓库内的 LICENSE 文件,未凭记忆。

---

## 一、随本仓库分发的代码

| 组件 | 位置 | 来源 | 许可证 | 备注 |
|---|---|---|---|---|
| **SAM2-UNet** | `vendor/SAM2-UNet-main/` | github.com/WZH0120/SAM2-UNet | **Apache-2.0**(见 `vendor/SAM2-UNet-main/LICENSE`) | 其 `sam2/` 子目录来自 Meta 的 segment-anything-2,同为 Apache-2.0 |
| **SAM2 / Hiera 权重** | `sam2_hiera_large.pt`(不随仓库提交) | dl.fbaipublicfiles.com | **Apache-2.0**(随 Meta 模型发布) | 只在本机/镜像内使用,不进入 git |
| **CellBinDB 数据** | 不入库(数据盘) | Zenodo 14312044 / GigaScience giaf069 | **MIT**(官方 cs-benchmark 仓库根 LICENSE,Copyright 2024 BGI Research) | ⚠️ 但 `src/eval/metrics.py`、`cell_eval_multi.py`、`utils.py` 文件头带 **Van Valen Lab 的 modified Apache-2.0**,明文限"non-commercial academic purposes only" ⇒ **`metrics.py` 不可随复现包再分发** |

> 我们**没有**把 `cs-benchmark/src/eval/metrics.py` 复制进本仓库。
> `audit/corrected_eval.py` 是按指标定义独立实现的,不含上游代码(见该文件头部说明)。

---

## 二、运行时依赖(不随仓库分发,由 pip 安装)

| 依赖 | 许可证 |
|---|---|
| PyTorch / torchvision | BSD-3-Clause |
| timm | Apache-2.0 |
| tifffile / imagecodecs | BSD-3-Clause |
| scikit-image / scipy / numpy | BSD-3-Clause |
| opencv-python-headless | Apache-2.0(OpenCV 4.x 起) |
| hydra-core / omegaconf | MIT / BSD-3-Clause |
| pandas / matplotlib | BSD-3-Clause / PSF-based |

---

## 三、投稿前必须确认的两件事

1. **本项目自身的许可证**:需要作者决定(常见选择 MIT / Apache-2.0 / CC-BY-4.0 文档)。
   在此之前,`cellseg-plan/LICENSE` 保持缺失,并在 README 里写明"许可证待定"。
2. **复现包的内容边界**:
   - 可以分发:本项目自己的 `audit/`、`train/`、`paper/`、以及 SAM2-UNet 的未修改副本(保留其 LICENSE 与 NOTICE);
   - **不可以分发**:`cs-benchmark/src/eval/metrics.py`(非商业条款);
   - 数据以**下载脚本 + sha256** 的形式提供,不直接打包 CellBinDB。
