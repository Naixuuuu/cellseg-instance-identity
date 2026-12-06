#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CellBinDB 数据集 / 划分工具(训练管线唯一入口)。

这个模块只做三件事：

1. ``CellBinDBDataset`` —— 按 manifest 读图与实例掩膜，统一成
   ``image (3,S,S) float32`` / ``inst (S,S) int32`` / ``sem (1,S,S) float32`` /
   ``valid (1,S,S) bool``，train 模式下做 D4 几何增强(翻转 + 90° 旋转，
   图像与实例**像素级同步**)。
2. ``split_manifest`` —— 按 ``source_group`` 隔离的 train/val/test 划分
   (同一来源分组绝不跨 split)，返回划分字典并附 sha256(记录"同一划分")。
3. ``collate_fn`` —— 直接转发 ``torch.utils.data.default_collate``。

关键实现约束(与论文口径一致，改之前先看这里)
--------------------------------------------
* 归一化：uint8 → /255，uint16 → /65535，浮点按"已归一化"处理并 clip 到 [0,1]；
  1 通道复制成 3 通道，3 通道原样；最后做 ImageNet mean/std 归一化。
* 实例掩膜：读成 int32，resize 用 nearest 的**整数索引采样**(纯 numpy 实现，
  结果不经过任何浮点运算)，绝不用双线性/双三次；resize 后断言
  "非零标签集合 ⊆ 原始标签集合"(见 ``assert_labels_preserved``)。
* 标签非连续(全库最小 2、最大 5501)，只能按"标签值是否相等"使用，
  **不能按数值大小**做阈值/排序/概率等任何推理。
* ``sem`` 由实例掩膜导出 ``(inst > 0).float()``，保证两路监督完全一致；
  manifest 里的 ``mask``(uint8 0/255 语义掩膜)留给评估与可视化，训练不读。
* ``valid`` 通道：非正方形 tile 先补零成正方形再 resize，``valid`` 标出真实像素区
  (等边 tile 纯 resize 时全 True)。
* 没有 torch 时本模块仍可 import(方便在无 GPU 机器上跑 ``split_manifest`` 与
  纯 numpy 变换)，只有实例化 Dataset / 调用 ``collate_fn`` 时才抛带提示的 ImportError。

与训练 / 评测脚本的联调口径
--------------------------
``split_manifest`` 只返回划分字典(并可选落盘 ``split.json``)，**不会**改写原始
manifest；``CellBinDBDataset`` 接受两种输入：

1. ``manifest.json``(JSON 列表)：没有 split 字段时按 ``seed=20260919`` 现算划分，
   同一份 manifest 每次算出来的 split 与 sha256 都相同；
2. **带 split 字段的 manifest**(推荐给 ``evaluate.py`` 这种按 ``record["split"]``
   筛 tile 的脚本)：用 ``python cellseg_data.py --manifest m.json --out split.json
   --annotate-out manifest.split.json`` 生成，它就是在原始记录上多一个 ``split`` 字段，
   既不改变图片路径也不改变任何统计量。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import tifffile

try:  # 允许在没有 torch 的机器上 import 本模块的纯 numpy 部分
    import torch
    from torch.utils.data import Dataset as _TorchDataset

    _TORCH_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover - 只在无 torch 环境触发
    torch = None
    _TorchDataset = object
    _TORCH_IMPORT_ERROR = _exc

HAS_TORCH = torch is not None

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_SPLIT_SEED = 20260919
SPLIT_NAMES = ("train", "val", "test")
# 划分时允许每个 split 偏离目标 tile 数的上限(按全库 tile 数归一，且至少 1 个 tile)
SPLIT_BAND_FRAC = 0.01
# 覆盖种子阶段：被预先放进 val/test 的组，最多占该 split 目标 tile 数的这个比例
SPLIT_SEED_SHARE = 0.4
# 微调阶段对"某个 split 完全缺少某染色域"的惩罚权重(按 1/该染色组数 加权，稀有域更贵)
SPLIT_COVER_WEIGHT = 0.1


# --------------------------------------------------------------------------
# torch 依赖提示
# --------------------------------------------------------------------------
def _require_torch(action: str) -> None:
    """需要 torch 的动作统一在这里给出清晰提示。"""
    if torch is None:
        raise ImportError(
            "%s requires torch, but `import torch` failed: %r\n"
            "Install it on the GPU machine (e.g. `pip install torch --index-url "
            "https://download.pytorch.org/whl/cu121`) and retry. "
            "Note: build_manifest.py, split_manifest() and the pure-numpy helpers "
            "work without torch." % (action, _TORCH_IMPORT_ERROR)
        )


# --------------------------------------------------------------------------
# 读图 / 读实例掩膜
# --------------------------------------------------------------------------
def scale_to_unit_interval(arr: np.ndarray) -> np.ndarray:
    """按 dtype 把图像缩到 [0,1] 的 float32。

    uint8 → /255；uint16 → /65535；bool → 0/1；
    浮点输入视为"已归一化"，只做 clip(不再缩放，避免把 float 图二次除)；
    其它整型按该类型的上限缩放(防御性，实测数据只有 uint8 / uint16)。
    """
    arr = np.asarray(arr)
    if arr.dtype == np.dtype(np.uint8):
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.dtype(np.uint16):
        return arr.astype(np.float32) / 65535.0
    if arr.dtype == np.dtype(np.bool_):
        return arr.astype(np.float32)
    if arr.dtype.kind == "f":
        return np.clip(arr.astype(np.float32), 0.0, 1.0)
    if arr.dtype.kind in "iu":
        max_value = float(np.iinfo(arr.dtype).max)
        return np.clip(arr.astype(np.float32) / max_value, 0.0, 1.0)
    raise TypeError("unsupported image dtype: %s" % arr.dtype)


def ensure_three_channels(image: np.ndarray) -> np.ndarray:
    """(H,W,1) → (H,W,3) 复制；3 通道原样；其它通道数报错(实测只有 1 / 3 通道)。"""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("expected (H,W,C) array, got shape %r" % (image.shape,))
    n_ch = int(image.shape[2])
    if n_ch == 3:
        return np.ascontiguousarray(image, dtype=np.float32)
    if n_ch == 1:
        return np.ascontiguousarray(np.repeat(image, 3, axis=2), dtype=np.float32)
    raise ValueError("expected 1 or 3 channels, got %d" % n_ch)


def load_image(path: str) -> np.ndarray:
    """读原图并返回 (H,W,3) float32、取值 [0,1] 的数组(未做 ImageNet 归一化)。

    兼容 ``(H,W)`` / ``(H,W,1)`` / ``(H,W,3)`` 以及少数存成 ``(C,H,W)`` 的 tif。

    在缩放后额外做**逐图稳健归一化**(1%–99% 分位拉伸):本数据集的图像横跨
    uint8/uint16、单/三通道、强度中位数 4–4846,逐图拉伸把这一域差异压掉,
    相当于把"外观条件化归一化"用一个无参数版本落地。它不引入任何标签信息。
    """
    arr = np.asarray(tifffile.imread(path))
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim == 3:
        if arr.shape[-1] not in (1, 3) and arr.shape[0] in (1, 3):
            arr = np.moveaxis(arr, 0, -1)
    else:
        raise ValueError("unsupported image ndim=%d for %s" % (arr.ndim, path))
    x = ensure_three_channels(scale_to_unit_interval(arr))
    lo = np.percentile(x, 1.0)
    hi = np.percentile(x, 99.0)
    if hi - lo > 1e-6:
        x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x.astype(np.float32, copy=False)


def load_instance(path: str) -> np.ndarray:
    """读实例标签为 (H,W) int32。

    只做 dtype 转换，**不做任何数值映射**：标签是非连续的(2..5501)，
    其数值大小没有语义，必须原样保留以便按"标签值相等"使用。
    """
    arr = np.asarray(tifffile.imread(path))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError("instance mask must be 2D, got shape %r (%s)" % (arr.shape, path))
    return arr.astype(np.int32, copy=False)


# --------------------------------------------------------------------------
# 几何:补边 / nearest resize / 增强
# --------------------------------------------------------------------------
def _nearest_indices(n_in: int, n_out: int) -> np.ndarray:
    """nearest 重采样的整数下标映射：输出第 i 个像素 → 输入第 floor(i*n_in/n_out) 个。

    纯整数运算，输出像素值一定来自输入像素值，不会被插值"污染"。
    """
    return (np.arange(int(n_out), dtype=np.int64) * int(n_in)) // int(n_out)


def nearest_resize_labels(inst: np.ndarray, size: int) -> np.ndarray:
    """实例标签的 nearest resize，返回 (size,size) int32。

    用整数下标 gather 实现(不经过浮点、不经过任何插值)，
    因此 resize 后只可能出现原图已有的标签值。
    """
    inst = np.asarray(inst)
    if inst.ndim != 2:
        raise ValueError("expected 2D instance mask, got shape %r" % (inst.shape,))
    yi = _nearest_indices(inst.shape[0], size)
    xi = _nearest_indices(inst.shape[1], size)
    return np.ascontiguousarray(inst[yi][:, xi], dtype=np.int32)


def nearest_resize_bool(mask: np.ndarray, size: int) -> np.ndarray:
    """布尔有效区掩膜的 nearest resize(与标签用同一套下标映射)。"""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("expected 2D mask, got shape %r" % (mask.shape,))
    yi = _nearest_indices(mask.shape[0], size)
    xi = _nearest_indices(mask.shape[1], size)
    return np.ascontiguousarray(mask[yi][:, xi], dtype=np.bool_)


def pad_to_square(image: np.ndarray, inst: np.ndarray):
    """把 (H,W,3) 图像与 (H,W) 实例补零成 max(H,W) 正方形。

    返回 ``(image, inst, valid)``，``valid`` 为 (H,W) bool、原始区域为 True。
    等边 tile(实测的 256×256 与 512×512)原样返回、valid 全 True。
    """
    image = np.asarray(image)
    inst = np.asarray(inst)
    if image.ndim != 3 or inst.ndim != 2:
        raise ValueError("expected image (H,W,C) and inst (H,W), got %r / %r" % (image.shape, inst.shape))
    if image.shape[:2] != inst.shape:
        raise ValueError("image/instance shape mismatch: %r vs %r" % (image.shape, inst.shape))
    h, w = int(inst.shape[0]), int(inst.shape[1])
    valid = np.ones((h, w), dtype=bool)
    if h == w:
        return image, inst, valid

    side = max(h, w)
    image_p = np.zeros((side, side, image.shape[2]), dtype=image.dtype)
    inst_p = np.zeros((side, side), dtype=inst.dtype)
    valid_p = np.zeros((side, side), dtype=bool)
    image_p[:h, :w] = image
    inst_p[:h, :w] = inst
    valid_p[:h, :w] = valid
    return image_p, inst_p, valid_p


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """图像重采样到 (size,size,3) float32(双线性 + 抗锯齿)。

    图像是连续信号，用双线性；实例标签用 ``nearest_resize_labels``，两者分开处理。
    """
    _require_torch("resize_image")
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("expected (H,W,C) image, got shape %r" % (image.shape,))
    t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]
    try:
        out = torch.nn.functional.interpolate(
            t, size=(int(size), int(size)), mode="bilinear", align_corners=False, antialias=True
        )
    except TypeError:  # 老版本 torch 不支持 antialias 关键字
        out = torch.nn.functional.interpolate(
            t, size=(int(size), int(size)), mode="bilinear", align_corners=False
        )
    return out[0].numpy().transpose(1, 2, 0).astype(np.float32, copy=False)


def augment_arrays(
    image: np.ndarray,
    inst: np.ndarray,
    valid: np.ndarray,
    hflip: bool = False,
    vflip: bool = False,
    k: int = 0,
):
    """对 (3,H,W) 图像、(H,W) 实例、(H,W) 有效区做**同一组** D4 变换。

    同步性靠"三者执行完全相同的切片 / ``np.rot90``"保证：
    图像在 (H,W) 两个空间轴上变换，实例与 valid 也在同样的轴上变换，
    因此 ``inst[y, x]`` 与 ``image[:, y, x]`` 始终指同一个像素。
    """
    image = np.asarray(image)
    inst = np.asarray(inst)
    valid = np.asarray(valid)
    if image.ndim != 3:
        raise ValueError("expected image (3,H,W), got shape %r" % (image.shape,))
    if inst.shape != image.shape[1:]:
        raise ValueError("image/instance spatial mismatch: %r vs %r" % (image.shape, inst.shape))
    if valid.shape != inst.shape:
        raise ValueError("valid/instance shape mismatch: %r vs %r" % (valid.shape, inst.shape))

    if hflip:
        image = image[:, :, ::-1]
        inst = inst[:, ::-1]
        valid = valid[:, ::-1]
    if vflip:
        image = image[:, ::-1, :]
        inst = inst[::-1, :]
        valid = valid[::-1, :]
    kk = int(k) % 4
    if kk:
        image = np.rot90(image, kk, axes=(1, 2))
        inst = np.rot90(inst, kk)
        valid = np.rot90(valid, kk)

    return (
        np.ascontiguousarray(image, dtype=np.float32),
        np.ascontiguousarray(inst, dtype=np.int32),
        np.ascontiguousarray(valid, dtype=np.bool_),
    )


# --------------------------------------------------------------------------
# 标签不污染断言
# --------------------------------------------------------------------------
def assert_labels_preserved(before: np.ndarray, after: np.ndarray, tile_id: str = "") -> None:
    """断言 after 的非零标签集合 ⊆ before 的非零标签集合。

    这是"resize / 增强不污染标签"的硬检查：nearest 采样只复制像素值，
    所以新图里绝不能出现原图没有的标签(例如两个标签被插值出来的中间值、
    或被平滑出来的 0.x 被取整成的新编号)。
    """
    before = np.asarray(before)
    after = np.asarray(after)
    if after.size and int(after.min()) < 0:
        raise AssertionError("negative labels after resize/augment (tile=%r)" % (tile_id,))
    src = np.unique(before[before > 0])
    dst = np.unique(after[after > 0])
    if dst.size == 0:
        return
    if src.size == 0:
        raise AssertionError(
            "label pollution: tile %r had no foreground labels but produced %d label(s) %r"
            % (tile_id, dst.size, dst[:10].tolist())
        )
    extra = dst[~np.isin(dst, src)]
    if extra.size:
        raise AssertionError(
            "label pollution after resize/augment (tile=%r): %d label(s) %r not in source labels "
            "(source has %d labels, min=%d, max=%d)"
            % (tile_id, extra.size, extra[:10].tolist(), src.size, int(src.min()), int(src.max()))
        )


# --------------------------------------------------------------------------
# manifest 读取
# --------------------------------------------------------------------------
def load_manifest(manifest_path: str):
    """读 manifest.json，返回 ``(records, precomputed_splits)``。

    ``build_manifest.py`` 产出的是 JSON 列表；这里额外兼容
    ``{"tiles": [...]}`` / ``{"records": [...], "splits": {...}}`` 两种包装，
    方便把划分结果和记录放进同一个文件(有 ``splits`` 时优先使用它)。
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    precomputed = None
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = None
        for key in ("tiles", "records", "manifest"):
            if isinstance(data.get(key), list):
                records = data[key]
                break
        if records is None:
            raise ValueError(
                "manifest dict must contain a 'tiles' or 'records' list: %s" % manifest_path
            )
        splits = data.get("splits")
        if isinstance(splits, dict):
            precomputed = {name: list(splits.get(name, [])) for name in SPLIT_NAMES}
    else:
        raise ValueError("manifest must be a JSON list or dict: %s" % manifest_path)

    if not records:
        raise ValueError("empty manifest: %s" % manifest_path)
    for rec in records:
        if not isinstance(rec, dict) or "tile_id" not in rec:
            raise ValueError("each manifest record must be a dict with 'tile_id': %s" % manifest_path)
    return records, precomputed


# --------------------------------------------------------------------------
# 数据划分(按 source_group 隔离)
# --------------------------------------------------------------------------
def _normalise_ratio(ratios) -> "list[float]":
    """校验 ratios 是 3 个非负数且和为 1。"""
    if len(ratios) != len(SPLIT_NAMES):
        raise ValueError("ratios must have %d entries, got %r" % (len(SPLIT_NAMES), ratios))
    values = [float(x) for x in ratios]
    if any(x < 0 for x in values):
        raise ValueError("ratios must be non-negative, got %r" % (ratios,))
    total = float(sum(values))
    if abs(total - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1.0, got %r (sum=%r)" % (ratios, total))
    return values


def _group_order_key(group: str, n_tiles: int, seed: int):
    """组的处理顺序键：tile 多的组先分(贪心大块优先)，同大小按 sha256(seed:group) 定序。

    用 sha256 而不是 random，好处是跨进程/跨平台/跨 Python 版本都稳定，
    同时 seed 仍然能改变同大小组之间的先后(即影响划分结果)。
    """
    digest = hashlib.sha256(("%d:%s" % (seed, group)).encode("utf-8")).hexdigest()
    return (-n_tiles, digest, group)


def _term(name, stain_counter, targets, global_frac, stain_weight):
    """单个 split 的染色偏差(按该 split 的目标 tile 数归一)与"加权缺失"。

    缺失权重用 ``1 / 该染色在全库的组数``：组数越少(越难被覆盖到，例如只有 2 个组的
    10×Genomics_DAPI)，整域缺席的代价越大。这样微调阶段不会为了补一个组数很多的染色
    (如 HE，36 个组)而丢掉一个稀有染色域。
    """
    t = max(targets[name], 1e-9)
    dev = 0.0
    missing = 0.0
    for stain, frac in global_frac.items():
        count = stain_counter.get(stain, 0)
        dev += ((count - t * frac) / t) ** 2
        if count == 0:
            missing += stain_weight.get(stain, 1.0)
    return dev / max(len(global_frac), 1), missing


def _score(stain_counts, targets, global_frac, stain_weight):
    """整个划分的得分 = 平均染色比例偏差 + 稀有染色缺失惩罚。

    全库只有 2 个 10×Genomics_DAPI 组(各 50 tile)，三个 split 不可能都见到它，
    所以缺失只做"尽量避免整个染色域缺席、且优先保住稀有域"，不强制。
    """
    dev = 0.0
    missing = 0.0
    for name in SPLIT_NAMES:
        d, m = _term(name, stain_counts[name], targets, global_frac, stain_weight)
        dev += d
        missing += m
    return dev + SPLIT_COVER_WEIGHT * missing


def _polish_assignments(ids, group_names, stain_counts, groups, group_stain, targets,
                        global_frac, stain_weight, band, max_pass=25):
    """在 band 允许的范围内做单组移动/整组交换，降低染色比例偏差。

    ``band`` 是允许偏离目标 tile 数的上限；任何会让某个 split 越界的候选直接丢掉，
    因此微调不会破坏 0.7/0.15/0.15 的比例。只接受严格变好的移动，避免来回震荡。
    """
    counts = {name: len(ids[name]) for name in SPLIT_NAMES}
    terms, missing = {}, {}
    for name in SPLIT_NAMES:
        terms[name], missing[name] = _term(name, stain_counts[name], targets, global_frac, stain_weight)
    current = sum(terms.values()) + SPLIT_COVER_WEIGHT * sum(missing.values())

    for _ in range(max_pass):
        best = None  # (gain, kind, src, dst, g_move, g_back)

        # ---- 单组移动 ----
        for src in SPLIT_NAMES:
            if len(group_names[src]) < 2:
                continue
            for dst in SPLIT_NAMES:
                if dst == src:
                    continue
                for g in group_names[src]:
                    size = len(groups[g])
                    if any(abs(counts[x] + (size if x == dst else 0) - (size if x == src else 0)
                               - targets[x]) > band for x in SPLIT_NAMES):
                        continue
                    moved = Counter(stain_counts[src])
                    moved.subtract(group_stain[g])
                    gained = Counter(stain_counts[dst])
                    gained.update(group_stain[g])
                    t_src = _term(src, moved, targets, global_frac, stain_weight)
                    t_dst = _term(dst, gained, targets, global_frac, stain_weight)
                    score = (current - terms[src] - terms[dst]
                             + t_src[0] + t_dst[0]
                             + SPLIT_COVER_WEIGHT * (t_src[1] + t_dst[1] - missing[src] - missing[dst]))
                    gain = current - score
                    if gain > 1e-12 and (best is None or gain > best[0] + 1e-15):
                        best = (gain, "move", src, dst, g, None)

        # ---- 整组交换(交换两个不同大小的组，顺带微调 tile 数) ----
        for i, a in enumerate(SPLIT_NAMES):
            for b in SPLIT_NAMES[i + 1:]:
                for g1 in group_names[a]:
                    for g2 in group_names[b]:
                        delta = len(groups[g1]) - len(groups[g2])
                        if delta == 0:
                            continue
                        if any(abs(counts[x] + (-delta if x == a else 0) + (delta if x == b else 0)
                                   - targets[x]) > band for x in SPLIT_NAMES):
                            continue
                        st_a = Counter(stain_counts[a])
                        st_a.subtract(group_stain[g1])
                        st_a.update(group_stain[g2])
                        st_b = Counter(stain_counts[b])
                        st_b.subtract(group_stain[g2])
                        st_b.update(group_stain[g1])
                        t_a = _term(a, st_a, targets, global_frac, stain_weight)
                        t_b = _term(b, st_b, targets, global_frac, stain_weight)
                        score = (current - terms[a] - terms[b]
                                 + t_a[0] + t_b[0]
                                 + SPLIT_COVER_WEIGHT * (t_a[1] + t_b[1] - missing[a] - missing[b]))
                        gain = current - score
                        if gain > 1e-12 and (best is None or gain > best[0] + 1e-15):
                            best = (gain, "swap", a, b, g1, g2)

        if best is None:
            break
        _, kind, a, b, g1, g2 = best
        if kind == "move":
            moving = set(groups[g1])
            ids[a] = [tid for tid in ids[a] if tid not in moving]
            ids[b].extend(groups[g1])
            group_names[a].remove(g1)
            group_names[b].append(g1)
            stain_counts[a].subtract(group_stain[g1])
            stain_counts[b].update(group_stain[g1])
        else:
            in_a, in_b = set(groups[g1]), set(groups[g2])
            ids[a] = [tid for tid in ids[a] if tid not in in_a] + list(groups[g2])
            ids[b] = [tid for tid in ids[b] if tid not in in_b] + list(groups[g1])
            group_names[a].remove(g1)
            group_names[a].append(g2)
            group_names[b].remove(g2)
            group_names[b].append(g1)
            stain_counts[a].subtract(group_stain[g1])
            stain_counts[a].update(group_stain[g2])
            stain_counts[b].subtract(group_stain[g2])
            stain_counts[b].update(group_stain[g1])

        for name in (a, b):
            if stain_counts[name]:
                stain_counts[name] = Counter({k: v for k, v in stain_counts[name].items() if v > 0})
            terms[name], missing[name] = _term(name, stain_counts[name], targets, global_frac, stain_weight)
        counts = {name: len(ids[name]) for name in SPLIT_NAMES}
        current = sum(terms.values()) + SPLIT_COVER_WEIGHT * sum(missing.values())

    return ids, group_names, stain_counts


def _repair_empty_splits(ids, group_names, stain_counts, groups, group_stain, rank):
    """让每个 split 至少有一个组(组数 < 3 时做不到，允许空)。"""
    for name in SPLIT_NAMES:
        if group_names[name]:
            continue
        donors = [d for d in SPLIT_NAMES if len(group_names[d]) >= 2]
        if not donors:
            continue
        donor = max(donors, key=lambda d: (len(group_names[d]), len(ids[d]), d))
        move = min(group_names[donor], key=lambda g: (len(groups[g]), rank[g]))
        moving = set(groups[move])
        group_names[donor].remove(move)
        group_names[name].append(move)
        ids[donor] = [tid for tid in ids[donor] if tid not in moving]
        ids[name].extend(groups[move])
        stain_counts[donor].subtract(group_stain[move])
        stain_counts[name].update(group_stain[move])
        for stain in list(stain_counts[donor]):
            if stain_counts[donor][stain] <= 0:
                del stain_counts[donor][stain]
    return ids, group_names, stain_counts


def split_manifest(
    manifest,
    seed: int = DEFAULT_SPLIT_SEED,
    ratios=(0.7, 0.15, 0.15),
    out_path: "str | None" = None,
) -> dict:
    """按 ``source_group`` 隔离做 train/val/test 划分。

    做法(三阶段，全部确定性，只依赖 seed)
    ------------------------------------
    1. **覆盖种子**：给 ``test`` / ``val`` 各补一个"该染色下最小的组"，条件是
       组大小 ≤ 目标 split 的 40%，且该染色至少还剩 1 个组给 train。
       目的是让小 split 也见到尽量多的染色域(全库 6 个染色域、10×Genomics 的组
       最大有 108 tile，不先放种子的话 val/test 会一个 10× 组都分不到)。
    2. **容量水填**：剩余组按 tile 数从大到小，分给"加入后剩余容量最大"的 split；
       任何 split 都不允许超过 ``目标数 + band``(band = 1% 的全库 tile 数)，
       否则 108 tile 的大组会把 val/test 挤爆。大组因此自然落到 train。
    3. **带内微调**：在 band 允许的范围内做单组移动 / 整组交换，只接受严格降低
       "染色比例偏差 + 域缺失惩罚" 的改动，因此比例不会被改坏。
    4. 空 split 修补，然后做完备性自检(每个 tile 恰好一个 split、组绝不跨 split)，
       最后对 tile_id 排序后算 sha256(只覆盖 seed / ratios / splits)。

    返回的 dict 含：``seed`` / ``ratios`` / ``counts`` / ``actual_ratios`` /
    ``stain_counts``(每个 split 的染色构成，用来核对比例) / ``n_groups`` /
    ``n_tiles`` / ``groups``(每个 split 有哪些 source_group) / ``splits``(每个
    split 的 tile_id 列表) / ``sha256``。
    ``out_path`` 非空时把整个 dict 写成 JSON(便于固定"同一划分文件")。
    注意：本函数**不改写** manifest 里的记录；若下游(如 evaluate.py)按
    ``record["split"]`` 筛 tile，请用 ``annotate_manifest`` 另存一份带 split 字段的
    manifest(CLI: ``--annotate-out``)。
    """

    ratios = _normalise_ratio(ratios)
    records = list(manifest)
    if not records:
        raise ValueError("cannot split an empty manifest")

    tile_ids = []
    groups = defaultdict(list)
    group_stain = defaultdict(Counter)
    global_stain = Counter()
    for rec in records:
        if not isinstance(rec, dict):
            raise TypeError("manifest records must be dicts, got %r" % type(rec).__name__)
        tile_id = rec["tile_id"]
        group = rec.get("source_group") or rec.get("tile_id")
        stain = rec.get("stain", "?")
        tile_ids.append(tile_id)
        groups[group].append(tile_id)
        group_stain[group][stain] += 1
        global_stain[stain] += 1

    if len(set(tile_ids)) != len(tile_ids):
        duplicates = [tid for tid, n in Counter(tile_ids).items() if n > 1]
        raise ValueError("duplicate tile_id in manifest: %r" % duplicates[:5])

    n_total = len(tile_ids)
    targets = {name: n_total * ratios[i] for i, name in enumerate(SPLIT_NAMES)}
    global_frac = {stain: n / n_total for stain, n in global_stain.items()}

    assigned_ids = {name: [] for name in SPLIT_NAMES}
    assigned_groups = {name: [] for name in SPLIT_NAMES}
    assigned_stain = {name: Counter() for name in SPLIT_NAMES}

    ordered = sorted(
        groups.items(), key=lambda kv: _group_order_key(kv[0], len(kv[1]), seed)
    )
    rank = {group: i for i, (group, _) in enumerate(ordered)}
    band = max(1.0, SPLIT_BAND_FRAC * n_total)
    remaining = {group for group, _ in ordered}

    def take(group, name):
        assigned_ids[name].extend(groups[group])
        assigned_groups[name].append(group)
        assigned_stain[name].update(group_stain[group])
        remaining.discard(group)

    # ---- 阶段 1：覆盖种子(只在组足够小、且 train 还能留下同染色组时做) ----
    by_stain = defaultdict(list)
    for group, _ in ordered:
        for stain in group_stain[group]:
            by_stain[stain].append(group)
    for stain in by_stain:
        by_stain[stain].sort(key=lambda g: (len(groups[g]), rank[g]))
    # 稀有染色(组数少)整域缺席的代价更高：权重 = 1 / 该染色的组数
    stain_weight = {stain: 1.0 / max(1, len(by_stain[stain])) for stain in global_frac}

    for name in ("test", "val"):
        for stain in sorted(by_stain, key=lambda s: (len(by_stain[s]), s)):
            if assigned_stain[name].get(stain, 0) > 0:
                continue
            available = [g for g in by_stain[stain] if g in remaining]
            if len(available) <= 1:  # 必须给 train 留一个同染色组
                continue
            for group in available:
                if len(assigned_ids[name]) + len(groups[group]) <= SPLIT_SEED_SHARE * targets[name]:
                    take(group, name)
                    break

    # ---- 阶段 2：容量水填(大组先分，任何 split 不得越过 目标 + band) ----
    for group in sorted(remaining, key=lambda g: (-len(groups[g]), rank[g])):
        best_name, best_key = None, None
        for name in SPLIT_NAMES:
            after = len(assigned_ids[name]) + len(groups[group])
            if after > targets[name] + band:
                continue
            cand = Counter(assigned_stain[name])
            cand.update(group_stain[group])
            view = dict(assigned_stain)
            view[name] = cand
            key = (-(targets[name] - after), _score(view, targets, global_frac, stain_weight), name)
            if best_key is None or key < best_key:
                best_key, best_name = key, name
        if best_name is None:  # 都越界：给欠得最多的 split(只会在极端小库出现)
            best_name = min(
                SPLIT_NAMES,
                key=lambda nm: (len(assigned_ids[nm]) + len(groups[group]) - targets[nm], nm),
            )
        take(group, best_name)

    # ---- 阶段 3：带内微调(只做不越界的移动/交换，优化染色比例) ----
    assigned_ids, assigned_groups, assigned_stain = _polish_assignments(
        assigned_ids, assigned_groups, assigned_stain,
        groups, group_stain, targets, global_frac, stain_weight, band,
    )

    # ---- 阶段 4：空 split 修补 ----
    assigned_ids, assigned_groups, assigned_stain = _repair_empty_splits(
        assigned_ids, assigned_groups, assigned_stain, groups, group_stain, rank,
    )

    splits = {name: sorted(assigned_ids[name]) for name in SPLIT_NAMES}
    groups_out = {name: sorted(assigned_groups[name]) for name in SPLIT_NAMES}
    counts = {name: len(splits[name]) for name in SPLIT_NAMES}

    # ---- 完备性自检：每个 tile 恰好一个 split、组不跨 split ----
    seen = Counter()
    for name in SPLIT_NAMES:
        seen.update(splits[name])
    if set(seen) != set(tile_ids) or any(v != 1 for v in seen.values()):
        raise AssertionError(
            "split is not a partition: %d tiles assigned, %d in manifest"
            % (sum(counts.values()), n_total)
        )
    tile_split = {tid: name for name in SPLIT_NAMES for tid in splits[name]}
    for group, ids in groups.items():
        owners = {tile_split[tid] for tid in ids}
        if len(owners) != 1:
            raise AssertionError("group %r spans splits %r (group isolation violated)" % (group, owners))

    payload = {
        "seed": int(seed),
        "ratios": ratios,
        "splits": splits,
    }
    sha256 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    result = {
        "seed": int(seed),
        "ratios": ratios,
        "n_tiles": n_total,
        "n_groups": len(groups),
        "counts": counts,
        "actual_ratios": {name: counts[name] / n_total for name in SPLIT_NAMES},
        "stain_counts": {name: dict(sorted(assigned_stain[name].items())) for name in SPLIT_NAMES},
        "groups": groups_out,
        "splits": splits,
        "sha256": sha256,
    }

    if out_path:
        out_path = os.path.abspath(os.path.expanduser(out_path))
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return result


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class CellBinDBDataset(_TorchDataset):
    """CellBinDB 分割数据集。

    参数
    ----
    manifest_path : str
        ``build_manifest.py`` 产出的 manifest.json(也接受同时含 ``records`` 与
        ``splits`` 的合并 JSON；纯 split 文件没有路径信息，不能单独用于 Dataset)。
    split : str
        ``"train"`` / ``"val"`` / ``"test"``。manifest 里没有 split 字段时，
        用 ``split_manifest(seed=20260919)`` 现算(确定性，天然一致)。
    size : int
        输出边长，默认 352。
    train_mode : bool
        True 时做随机水平/垂直翻转 + 随机 90° 旋转(图像与实例同步)。

    返回(每个样本)
    ----------------
    ``image (3,S,S) float32`` / ``inst (S,S) int32`` / ``sem (1,S,S) float32`` /
    ``tile_id (str)`` / ``valid (1,S,S) bool``
    """

    def __init__(self, manifest_path, split="train", size=352, train_mode=True):
        _require_torch("CellBinDBDataset")
        if split not in SPLIT_NAMES:
            raise ValueError("split must be one of %r, got %r" % (SPLIT_NAMES, split))
        self.manifest_path = os.path.abspath(os.path.expanduser(manifest_path))
        self.base_dir = os.path.dirname(self.manifest_path)
        self.split = split
        self.size = int(size)
        if self.size <= 0:
            raise ValueError("size must be positive, got %r" % (size,))
        self.train_mode = bool(train_mode)

        records, precomputed = load_manifest(self.manifest_path)
        ids = [rec["tile_id"] for rec in records]
        if len(set(ids)) != len(ids):
            duplicates = [tid for tid, n in Counter(ids).items() if n > 1]
            raise ValueError("duplicate tile_id in manifest: %r" % duplicates[:5])

        if precomputed is not None:
            tile_split = {tid: name for name, tids in precomputed.items() for tid in tids}
            for rec in records:
                if rec["tile_id"] in tile_split:
                    rec["split"] = tile_split[rec["tile_id"]]

        if all(rec.get("split") in SPLIT_NAMES for rec in records):
            selected = [rec["tile_id"] for rec in records if rec.get("split") == split]
            self.split_info = None
        else:
            self.split_info = split_manifest(records, seed=DEFAULT_SPLIT_SEED)
            selected = list(self.split_info["splits"][split])

        by_id = {rec["tile_id"]: rec for rec in records}
        self.records = records
        self.entries = [by_id[tid] for tid in sorted(selected)]
        if not self.entries:
            raise ValueError(
                "split %r is empty (manifest has %d records, %d groups); "
                "check the manifest or the split ratios"
                % (split, len(records), len({r.get("source_group") for r in records}))
            )

    # -- 路径解析：绝对路径直接用，相对路径相对 manifest 所在目录 ----
    def _path(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_dir, path)

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return "CellBinDBDataset(split=%r, n=%d, size=%d, train_mode=%r)" % (
            self.split,
            len(self.entries),
            self.size,
            self.train_mode,
        )

    def __getitem__(self, index: int) -> dict:
        rec = self.entries[index]
        tile_id = rec["tile_id"]

        image = load_image(self._path(rec["img"]))          # (H,W,3) float32, [0,1]
        inst = load_instance(self._path(rec["instancemask"]))  # (H,W) int32
        if image.shape[:2] != inst.shape:
            raise ValueError(
                "image/instance shape mismatch for %r: %r vs %r"
                % (tile_id, image.shape, inst.shape)
            )

        # 非正方形 tile：先补零成正方形，valid 标出真实像素区
        image, inst, valid = pad_to_square(image, inst)
        inst_before_resize = inst

        image = resize_image(image, self.size)                     # (S,S,3)
        inst = nearest_resize_labels(inst, self.size)              # (S,S)
        valid = nearest_resize_bool(valid, self.size)              # (S,S) bool
        # 硬检查：resize 后不准出现原图没有的标签
        assert_labels_preserved(inst_before_resize, inst, tile_id)

        image = np.ascontiguousarray(image.transpose(2, 0, 1))     # (3,S,S)

        if self.train_mode:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            k = random.randrange(4)
            image, inst, valid = augment_arrays(image, inst, valid, hflip=hflip, vflip=vflip, k=k)
            # 增强之后同样检查一次(旋转/翻转不应产生新标签)
            assert_labels_preserved(inst_before_resize, inst, tile_id)

        image = (image - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
        image = np.ascontiguousarray(image, dtype=np.float32)

        sem = (inst > 0).astype(np.float32)[None]                  # (1,S,S)
        valid = np.ascontiguousarray(valid, dtype=np.bool_)[None]  # (1,S,S)

        return {
            "image": torch.from_numpy(image),
            "inst": torch.from_numpy(np.ascontiguousarray(inst, dtype=np.int32)),
            "sem": torch.from_numpy(sem),
            "tile_id": tile_id,
            "valid": torch.from_numpy(valid),
        }


# --------------------------------------------------------------------------
# collate
# --------------------------------------------------------------------------
def collate_fn(batch):
    """默认 collate：直接转发 ``torch.utils.data.default_collate``。

    ``tile_id`` 是 str，会被拼成 list；其余张量按 batch 维拼接。
    """
    _require_torch("collate_fn")
    return torch.utils.data.default_collate(batch)


def annotate_manifest(records, split, out_path):
    """把划分结果写回一份**新的** manifest：每条记录多一个 ``split`` 字段。

    这是给 ``evaluate.py`` 这类"直接按 ``record['split']`` 筛 tile"的脚本用的联调口：
    输入 manifest 不会被改写，只生成一个新文件(例如 ``manifest.split.json``)，
    它既能被 ``CellBinDBDataset`` 直接打开(记录自带 split)，也能被评测脚本按字段过滤。
    """
    tile_to_split = {tid: name for name in SPLIT_NAMES for tid in split["splits"][name]}
    annotated = []
    for rec in records:
        item = dict(rec)
        item["split"] = tile_to_split.get(rec["tile_id"])
        annotated.append(item)
    missing = [item["tile_id"] for item in annotated if item["split"] not in SPLIT_NAMES]
    if missing:
        raise AssertionError("split is missing %d tile(s), e.g. %r" % (len(missing), missing[:5]))

    out_path = os.path.abspath(os.path.expanduser(out_path))
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(annotated, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out_path


# --------------------------------------------------------------------------
# CLI：固定一份划分并落盘(训练/评测共用同一个 split 文件)
# --------------------------------------------------------------------------
def main(argv: "list | None" = None) -> int:
    ap = argparse.ArgumentParser(description="Build a group-isolated train/val/test split.")
    ap.add_argument("--manifest", required=True, help="build_manifest.py 产出的 manifest.json")
    ap.add_argument("--out", default=None, help="输出 split.json(含 sha256)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.7, 0.15, 0.15),
        metavar=("TRAIN", "VAL", "TEST"),
        help="三个划分比例(默认 0.7 0.15 0.15)",
    )
    ap.add_argument(
        "--check-files",
        action="store_true",
        help="逐个检查 img/instancemask 是否存在(上机后第一次跑建议加上)",
    )
    ap.add_argument(
        "--annotate-out",
        default=None,
        metavar="PATH",
        help="另存一份带 split 字段的 manifest(供 evaluate.py 按 record['split'] 筛 tile)",
    )
    args = ap.parse_args(argv)

    records, _ = load_manifest(args.manifest)
    if args.check_files:
        missing = []
        for rec in records:
            for key in ("img", "instancemask"):
                path = rec[key] if os.path.isabs(rec[key]) else os.path.join(os.path.dirname(os.path.abspath(args.manifest)), rec[key])
                if not os.path.isfile(path):
                    missing.append(path)
        print("check-files: %d records, %d missing file(s)" % (len(records), len(missing)))
        for path in missing[:10]:
            print("  MISSING %s" % path)

    split = split_manifest(records, seed=args.seed, ratios=args.ratios, out_path=args.out)

    print("manifest : %s (%d tiles, %d groups)" % (os.path.abspath(args.manifest), split["n_tiles"], split["n_groups"]))
    for name in SPLIT_NAMES:
        print(
            "  %-5s : %4d tiles (%.3f)  %4d groups  stains=%s"
            % (
                name,
                split["counts"][name],
                split["actual_ratios"][name],
                len(split["groups"][name]),
                json.dumps(split["stain_counts"][name], ensure_ascii=False),
            )
        )
    print("sha256   : %s" % split["sha256"])
    if args.out:
        print("wrote    : %s" % os.path.abspath(args.out))
    if args.annotate_out:
        path = annotate_manifest(records, split, args.annotate_out)
        print("annotated: %s (%d records, 'split' field added)" % (path, len(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
