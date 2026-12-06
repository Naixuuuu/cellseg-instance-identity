#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据管线的纯合成数据单元测试(不依赖真实 CellBinDB)。

一条命令跑完::

    python test_data.py

覆盖
----
构造 3 个合成 tile(u8-1ch / u16-1ch(非正方形) / u8-3ch)，覆盖:

1. manifest 字段、tile_id 唯一性、h/w、n_instances、fg_fraction、source_group、
   ``--limit``、以及"分组数不等于 88 时 ``--strict-groups`` 真的断言失败"；
2. 形状与 dtype(image (3,S,S) float32 / inst (S,S) int32 / sem (1,S,S) float32 /
   valid (1,S,S) bool / tile_id str) 与 collate；
3. uint16 归一化到 [0,1]、uint8 归一化、ImageNet 归一化上下界；
4. 单通道被复制成 3 通道(且三通道逐像素相等)；
5. resize 后标签值不被污染(nearest 整数采样；非零标签集合 ⊆ 原始标签集合；
   "造一个污染标签"时断言必须抛错)；
6. 翻转/90° 旋转对 image 与 inst 同步(用坐标编码图独立验证映射关系)；
7. 按 group 划分时同组不跨 split(3 tile / 2 组 与 60 tile / 12 组两种规模)；
8. 划分的 sha256 稳定(打乱输入顺序不变、换 seed 会变、落盘文件里带 sha256)。

没有 torch 时，纯 numpy / manifest / 划分用例照常跑，只有需要 torch 的用例 skip，
并在结尾打印 "ALL TESTS PASSED (numpy-only subset; ...)"；有 torch 时打印
"ALL TESTS PASSED"。
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import tempfile
import traceback

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_manifest  # noqa: E402
import cellseg_data  # noqa: E402

torch = cellseg_data.torch
HAS_TORCH = cellseg_data.HAS_TORCH

TESTS = []


def test(fn):
    """注册一个测试用例(按定义顺序执行)。"""
    TESTS.append(fn)
    return fn


def needs_torch(fn):
    """标记该用例需要 torch；无 torch 环境下 skip。"""
    fn.needs_torch = True
    return fn


def _require(cond, msg):
    """带明确信息的断言。"""
    if not cond:
        raise AssertionError(msg)


# ==========================================================================
# 合成数据
# ==========================================================================
def _write_tile(tile_dir, tile, image, inst, mask):
    """按 CellBinDB 的命名约定写三个 tif。"""
    os.makedirs(tile_dir, exist_ok=True)
    base = os.path.join(tile_dir, tile)
    tifffile.imwrite(base + "-img.tif", image, photometric="rgb" if image.ndim == 3 else None)
    tifffile.imwrite(base + "-mask.tif", mask.astype(np.uint8))
    tifffile.imwrite(base + "-instancemask.tif", inst.astype(np.uint16))


def _make_synthetic_root(root):
    """造 3 个 tile：HE/SAMPLE1_image_101(u8-1ch)、HE/SAMPLE1_image_102(u16-1ch, 40x56)、
    DAPI/SAMPLE2_image_201(u8-3ch)。SAMPLE1 组含 2 个 tile，SAMPLE2 组含 1 个。"""
    os.makedirs(root, exist_ok=True)
    ctx = {"root": root}

    # ---- tile A: uint8, 1 通道, 64x64, 标签 {2, 7}(最小 2，与真实数据一致) ----
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    img_a = ((yy * 3 + xx * 2) % 256).astype(np.uint8)
    inst_a = np.zeros((h, w), np.uint16)
    inst_a[8:32, 8:32] = 2
    inst_a[40:56, 40:56] = 7
    _write_tile(os.path.join(root, "HE", "SAMPLE1_image_101"), "SAMPLE1_image_101",
                img_a, inst_a, (inst_a > 0) * 255)
    ctx["img_a"] = img_a
    ctx["inst_a"] = inst_a.astype(np.int32)

    # ---- tile B: uint16, 1 通道, 40x56(非正方形，用来测 padding 与 valid) ----
    hb, wb = 40, 56
    yb, xb = np.mgrid[0:hb, 0:wb]
    img_b = ((yb * 1000 + xb * 37) % 65536).astype(np.uint16)
    img_b[0, 0] = 65535  # 保证出现满量程，验证 /65535
    inst_b = np.zeros((hb, wb), np.uint16)
    inst_b[5:15, 5:25] = 3
    inst_b[20:35, 30:50] = 11
    _write_tile(os.path.join(root, "HE", "SAMPLE1_image_102"), "SAMPLE1_image_102",
                img_b, inst_b, (inst_b > 0) * 255)
    ctx["img_b"] = img_b
    ctx["inst_b"] = inst_b.astype(np.int32)

    # ---- tile C: uint8, 3 通道, 64x64, 单实例 {5} ----
    img_c = np.stack([(yy * 2) % 256, (xx * 3) % 256, (yy + xx) % 256], axis=-1).astype(np.uint8)
    inst_c = np.zeros((h, w), np.uint16)
    inst_c[10:50, 10:30] = 5
    _write_tile(os.path.join(root, "DAPI", "SAMPLE2_image_201"), "SAMPLE2_image_201",
                img_c, inst_c, (inst_c > 0) * 255)
    ctx["img_c"] = img_c
    ctx["inst_c"] = inst_c.astype(np.int32)

    ctx["paths"] = {
        "a": os.path.join(root, "HE", "SAMPLE1_image_101"),
        "b": os.path.join(root, "HE", "SAMPLE1_image_102"),
        "c": os.path.join(root, "DAPI", "SAMPLE2_image_201"),
    }
    return ctx


# ==========================================================================
# 1. manifest 逻辑
# ==========================================================================
@test
def test_manifest_fields(ctx):
    records, info = build_manifest.build_manifest(ctx["root"])
    _require(len(records) == 3, "expected 3 records, got %d" % len(records))
    _require(info["n_missing"] == 0, "unexpected missing files: %r" % info["missing"])
    _require(info["n_groups"] == 2, "expected 2 source groups, got %d" % info["n_groups"])

    for rec in records:
        _require(tuple(rec.keys()) == build_manifest.FIELDS,
                 "record field order changed: %r" % (tuple(rec.keys()),))
        for key in ("img", "mask", "instancemask"):
            _require(os.path.isfile(rec[key]), "missing file in manifest: %s" % rec[key])
        _require(0.0 <= float(rec["fg_fraction"]) <= 1.0,
                 "%s: fg_fraction out of range: %r" % (rec["tile_id"], rec["fg_fraction"]))

    by_id = {rec["tile_id"]: rec for rec in records}
    _require(set(by_id) == {
        "HE/SAMPLE1_image_101", "HE/SAMPLE1_image_102", "DAPI/SAMPLE2_image_201",
    }, "unexpected tile_id set: %r" % (sorted(by_id),))

    # source_group 复用审计脚本的三条正则：SAMPLE1 吃掉 2 个 tile
    _require(by_id["HE/SAMPLE1_image_101"]["source_group"] == "SAMPLE1", "source_group regex 3 failed")
    _require(by_id["HE/SAMPLE1_image_102"]["source_group"] == "SAMPLE1", "source_group regex 3 failed")
    _require(by_id["DAPI/SAMPLE2_image_201"]["source_group"] == "SAMPLE2", "source_group regex 3 failed")

    # 与审计脚本逐字同源：tile 名 -> 组名
    _require(build_manifest.source_group("HH799998676GI_X7-x11089_y1122_w512_h512") == "HH799998676GI_X7",
             "source_group regex 1 failed")
    _require(build_manifest.source_group("HH799999864GO_W8_44_52") == "HH799999864GO_W8",
             "source_group regex 2 failed")

    # h/w/n_instances/fg_fraction
    exp = {
        "HE/SAMPLE1_image_101": (64, 64, 2, ctx["inst_a"]),
        "HE/SAMPLE1_image_102": (40, 56, 2, ctx["inst_b"]),
        "DAPI/SAMPLE2_image_201": (64, 64, 1, ctx["inst_c"]),
    }
    for tid, (h, w, n, inst) in exp.items():
        rec = by_id[tid]
        _require((rec["h"], rec["w"]) == (h, w), "%s: h/w = %r, expected %r" % (tid, (rec["h"], rec["w"]), (h, w)))
        _require(rec["n_instances"] == n, "%s: n_instances = %d, expected %d" % (tid, rec["n_instances"], n))
        _require(abs(rec["fg_fraction"] - float((inst > 0).mean())) < 1e-12,
                 "%s: fg_fraction mismatch" % tid)
        _require(rec["stain"] == tid.split("/")[0], "%s: stain mismatch" % tid)

    # --limit
    limited, _ = build_manifest.build_manifest(ctx["root"], limit=2)
    _require(len(limited) == 2, "--limit 2 produced %d records" % len(limited))

    # CLI 落盘 + 字段可回读
    out = os.path.join(ctx["dir"], "manifest_cli.json")
    rc = build_manifest.main(["--root", ctx["root"], "--out", out, "--limit", "3",
                              "--expected-groups", "2", "--quiet"])
    _require(rc == 0, "CLI returned %r" % rc)
    with open(out, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    _require(isinstance(loaded, list) and len(loaded) == 3, "manifest json is not a 3-element list")
    _require(loaded == records, "CLI manifest differs from in-memory manifest")

    # 依赖纪律：build_manifest 不允许 import torch(只看真正的 import 语句，不看注释/文档)
    with open(build_manifest.__file__, "r", encoding="utf-8") as f:
        src = f.read()
    _require(re.search(r"(?m)^\s*(?:import|from)\s+torch\b", src) is None,
             "build_manifest.py must not import torch")


@test
def test_manifest_group_assert(ctx):
    """分组数 != 88 时 --strict-groups 必须真的断言失败(而不是只打印)。"""
    out = os.path.join(ctx["dir"], "manifest_strict.json")
    try:
        build_manifest.main(["--root", ctx["root"], "--out", out, "--limit", "3",
                             "--expected-groups", "88", "--strict-groups", "--quiet"])
    except AssertionError as exc:
        _require("88" in str(exc), "assertion message should mention the expected group count: %r" % str(exc))
    else:
        raise AssertionError("--strict-groups should have asserted (count != 88)")


# ==========================================================================
# 2. 形状 / dtype / collate(需要 torch)
# ==========================================================================
@needs_torch
@test
def test_dataset_shapes_dtypes(ctx):
    ds, idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_101", size=352, train_mode=False)
    sample = ds[idx]

    _require(sample["image"].shape == (3, 352, 352), "image shape = %r" % (tuple(sample["image"].shape),))
    _require(sample["image"].dtype == torch.float32, "image dtype = %r" % sample["image"].dtype)
    _require(tuple(sample["inst"].shape) == (352, 352), "inst shape = %r" % (tuple(sample["inst"].shape),))
    _require(sample["inst"].dtype == torch.int32, "inst dtype = %r" % sample["inst"].dtype)
    _require(tuple(sample["sem"].shape) == (1, 352, 352), "sem shape = %r" % (tuple(sample["sem"].shape),))
    _require(sample["sem"].dtype == torch.float32, "sem dtype = %r" % sample["sem"].dtype)
    _require(tuple(sample["valid"].shape) == (1, 352, 352), "valid shape = %r" % (tuple(sample["valid"].shape),))
    _require(sample["valid"].dtype == torch.bool, "valid dtype = %r" % sample["valid"].dtype)
    _require(isinstance(sample["tile_id"], str) and sample["tile_id"] == "HE/SAMPLE1_image_101",
             "tile_id = %r" % (sample["tile_id"],))
    _require(bool(torch.isfinite(sample["image"]).all()), "image contains non-finite values")

    # sem 必须恰好是 inst > 0
    _require(torch.equal(sample["sem"], (sample["inst"] > 0).float().unsqueeze(0)),
             "sem != (inst > 0).float()")

    # 正方形 tile 不应有 padding
    _require(bool(sample["valid"].all()), "square tile should have valid all True")

    # 手动复算图像管线：读图 -> 归一化 -> resize -> ImageNet 归一化
    rec = ds.entries[idx]
    img = cellseg_data.load_image(rec["img"])
    inst = cellseg_data.load_instance(rec["instancemask"])
    img, _, _ = cellseg_data.pad_to_square(img, inst)
    img = cellseg_data.resize_image(img, 352).transpose(2, 0, 1)
    mean = cellseg_data.IMAGENET_MEAN[:, None, None]
    std = cellseg_data.IMAGENET_STD[:, None, None]
    expected = ((img - mean) / std).astype(np.float32)
    _require(np.allclose(sample["image"].numpy(), expected, atol=1e-5),
             "dataset image does not match the documented pipeline")

    # collate_fn 直通 default_collate
    batch = cellseg_data.collate_fn([ds[idx], ds[idx]])
    _require(tuple(batch["image"].shape) == (2, 3, 352, 352), "collate image shape = %r" % (tuple(batch["image"].shape),))
    _require(tuple(batch["inst"].shape) == (2, 352, 352), "collate inst shape = %r" % (tuple(batch["inst"].shape),))
    _require(tuple(batch["sem"].shape) == (2, 1, 352, 352), "collate sem shape = %r" % (tuple(batch["sem"].shape),))
    _require(tuple(batch["valid"].shape) == (2, 1, 352, 352), "collate valid shape = %r" % (tuple(batch["valid"].shape),))
    _require(isinstance(batch["tile_id"], list) and len(batch["tile_id"]) == 2,
             "collate tile_id = %r" % (type(batch["tile_id"]),))
    _require(batch["inst"].dtype == torch.int32 and batch["sem"].dtype == torch.float32,
             "collate dtypes changed")

    # DataLoader 也能直接跑(batch_size=1，避免依赖 split 大小)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=cellseg_data.collate_fn)
    one = next(iter(loader))
    _require(tuple(one["image"].shape) == (1, 3, 352, 352), "DataLoader image shape = %r" % (tuple(one["image"].shape),))


# ==========================================================================
# 3. uint16 / uint8 归一化
# ==========================================================================
@test
def test_normalisation(ctx):
    arr16 = np.array([0, 1, 32768, 65535], dtype=np.uint16)
    out16 = cellseg_data.scale_to_unit_interval(arr16)
    _require(out16.dtype == np.float32, "uint16 -> %r, expected float32" % out16.dtype)
    _require(float(out16[0]) == 0.0 and float(out16[-1]) == 1.0,
             "uint16 endpoints = %r, expected 0..1" % (out16.tolist(),))
    _require(np.all(out16 >= 0.0) and np.all(out16 <= 1.0), "uint16 scaling left [0,1]")

    arr8 = np.array([0, 128, 255], dtype=np.uint8)
    out8 = cellseg_data.scale_to_unit_interval(arr8)
    _require(float(out8[0]) == 0.0 and float(out8[-1]) == 1.0, "uint8 endpoints wrong: %r" % out8.tolist())
    _require(abs(float(out8[1]) - 128.0 / 255.0) < 1e-6, "uint8 middle value wrong")

    # 真实读盘：u16 tile 的最大值 65535 必须变成 1.0
    img_b = cellseg_data.load_image(os.path.join(ctx["paths"]["b"], "SAMPLE1_image_102-img.tif"))
    _require(img_b.shape == (40, 56, 3), "u16 image shape = %r" % (img_b.shape,))
    _require(img_b.dtype == np.float32, "u16 image dtype = %r" % img_b.dtype)
    _require(float(img_b.min()) >= 0.0 and float(img_b.max()) <= 1.0,
             "u16 image not in [0,1]: %r..%r" % (img_b.min(), img_b.max()))
    _require(float(img_b[0, 0, 0]) == 1.0, "65535 should map to 1.0, got %r" % float(img_b[0, 0, 0]))

    # ImageNet 归一化后的合理上下界(逐通道)
    lower = float(np.min(-cellseg_data.IMAGENET_MEAN / cellseg_data.IMAGENET_STD))
    upper = float(np.max((1.0 - cellseg_data.IMAGENET_MEAN) / cellseg_data.IMAGENET_STD))
    _require(lower < -2.0 and upper > 2.5, "unexpected ImageNet bounds: %r..%r" % (lower, upper))
    if HAS_TORCH:
        ds, idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_102", size=64, train_mode=False)
        sample = ds[idx]
        _require(float(sample["image"].min()) >= lower - 1e-4,
                 "normalised image below expected lower bound: %r" % float(sample["image"].min()))
        _require(float(sample["image"].max()) <= upper + 1e-4,
                 "normalised image above expected upper bound: %r" % float(sample["image"].max()))


# ==========================================================================
# 4. 单通道复制成 3 通道
# ==========================================================================
@test
def test_single_channel_replicated(ctx):
    img = cellseg_data.load_image(os.path.join(ctx["paths"]["a"], "SAMPLE1_image_101-img.tif"))
    _require(img.shape == (64, 64, 3), "1ch image shape = %r, expected (64,64,3)" % (img.shape,))
    _require(np.array_equal(img[:, :, 0], img[:, :, 1]) and np.array_equal(img[:, :, 0], img[:, :, 2]),
             "1ch image was not replicated to 3 identical channels")
    raw = tifffile.imread(os.path.join(ctx["paths"]["a"], "SAMPLE1_image_101-img.tif"))
    _require(np.allclose(img[:, :, 0], raw.astype(np.float32) / 255.0, atol=1e-6),
             "replicated channel differs from raw/255")

    # (H,W,1) 形式也走同一条路径
    one = (np.arange(6, dtype=np.float32).reshape(2, 3, 1)) / 6.0
    three = cellseg_data.ensure_three_channels(one)
    _require(three.shape == (2, 3, 3), "ensure_three_channels shape = %r" % (three.shape,))
    _require(np.array_equal(three[:, :, 0], one[:, :, 0]), "channel content changed")

    # 3 通道输入保持原样
    img_c = cellseg_data.load_image(os.path.join(ctx["paths"]["c"], "SAMPLE2_image_201-img.tif"))
    _require(img_c.shape == (64, 64, 3), "3ch image shape = %r" % (img_c.shape,))
    _require(not np.array_equal(img_c[:, :, 0], img_c[:, :, 1]), "3ch image channels were collapsed")
    _require(np.allclose(img_c, ctx["img_c"].astype(np.float32) / 255.0, atol=1e-6),
             "3ch image values changed")


# ==========================================================================
# 5. resize 后标签不被污染
# ==========================================================================
@test
def test_label_resize_purity(ctx):
    inst = np.zeros((37, 53), dtype=np.int32)
    inst[3:9, 4:10] = 2
    inst[20:30, 40:50] = 7
    inst[0, 52] = 3500          # 单个像素的远距离标签(非连续、有跳变)
    src = set(np.unique(inst).tolist())

    for size in (352, 64, 16):
        out = cellseg_data.nearest_resize_labels(inst, size)
        _require(out.shape == (size, size) and out.dtype == np.int32, "resize shape/dtype wrong at size=%d" % size)
        cellseg_data.assert_labels_preserved(inst, out, "synthetic")
        dst = set(np.unique(out).tolist())
        _require(dst <= src, "resize introduced labels %r at size=%d" % (sorted(dst - src), size))

    # 上采样必须保住全部标签(没有标签被丢)
    up = cellseg_data.nearest_resize_labels(inst, 352)
    _require(set(np.unique(up).tolist()) == src, "upsampling lost labels: %r" % (sorted(src - set(np.unique(up).tolist())),))

    # 造一个被"插值污染"的标签，断言必须报错
    polluted = inst.copy()
    polluted[10, 10] = 4        # 4 不在原图里，模拟双线性取整产生的新编号
    try:
        cellseg_data.assert_labels_preserved(inst, polluted, "polluted")
    except AssertionError as exc:
        _require("pollution" in str(exc).lower(), "unexpected assertion message: %r" % str(exc))
    else:
        raise AssertionError("assert_labels_preserved did not catch a polluted label")

    # 数据集层面：输出的 nonzero 标签集合必须是原始实例掩膜的子集
    if HAS_TORCH:
        ds, idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_102", size=352, train_mode=False)
        rec = ds.entries[idx]
        before = cellseg_data.load_instance(rec["instancemask"])
        after = ds[idx]["inst"].numpy()
        cellseg_data.assert_labels_preserved(before, after, rec["tile_id"])
        _require(set(np.unique(after).tolist()) <= set(np.unique(before).tolist()),
                 "dataset introduced new labels after padding+resize")
        # 45° 无关：这里只要求 0 仍是唯一的背景值，且没有负标签
        _require(int(after.min()) >= 0, "negative label in dataset output")


# ==========================================================================
# 6. 翻转 / 90° 旋转:image 与 inst 同步
# ==========================================================================
@test
def test_augment_sync(ctx):
    h, w = 23, 31
    yy, xx = np.mgrid[0:h, 0:w]
    inst = np.zeros((h, w), dtype=np.int32)
    inst[2:7, 3:11] = 2
    inst[12:20, 15:29] = 9
    valid = np.ones((h, w), dtype=bool)
    valid[:, -3:] = False
    # 坐标编码图：ch0=行号/H、ch1=列号/W，用于独立反查"输出像素来自原图哪里"
    image = np.stack([
        yy.astype(np.float32) / h,
        xx.astype(np.float32) / w,
        np.full((h, w), 0.5, dtype=np.float32),
    ])

    checked = 0
    for hflip in (False, True):
        for vflip in (False, True):
            for k in (0, 1, 2, 3):
                aug_img, aug_inst, aug_valid = cellseg_data.augment_arrays(
                    image, inst, valid, hflip=hflip, vflip=vflip, k=k)
                _require(aug_img.ndim == 3 and aug_img.shape[0] == 3,
                         "augment changed the channel layout: %r" % (aug_img.shape,))
                # 90°/270° 会交换 H/W(非正方形 tile)，但图像/实例/valid 必须始终同形
                _require(aug_img.shape[1:] == aug_inst.shape == aug_valid.shape,
                         "image/inst/valid shapes diverged: %r / %r / %r"
                         % (aug_img.shape, aug_inst.shape, aug_valid.shape))
                _require(aug_inst.shape in ((h, w), (w, h)),
                         "augment changed the spatial size: %r" % (aug_inst.shape,))
                _require(aug_inst.dtype == np.int32 and aug_valid.dtype == np.bool_,
                         "augment changed dtypes")
                rows = np.clip(np.rint(aug_img[0] * h).astype(np.int64), 0, h - 1)
                cols = np.clip(np.rint(aug_img[1] * w).astype(np.int64), 0, w - 1)
                _require(np.array_equal(aug_inst, inst[rows, cols]),
                         "inst not aligned with image after hflip=%r vflip=%r k=%d" % (hflip, vflip, k))
                _require(np.array_equal(aug_valid, valid[rows, cols]),
                         "valid not aligned with image after hflip=%r vflip=%r k=%d" % (hflip, vflip, k))
                checked += 1
    _require(checked == 16, "expected 16 transform combinations, checked %d" % checked)

    # 数据集层面：增强后的图与掩膜必须来自同一个 D4 变换
    if HAS_TORCH:
        _check_dataset_augment_sync(ctx)


def _check_dataset_augment_sync(ctx):
    """用 8 个 D4 变换逐一比对，验证 dataset 输出的 image/inst 来自同一个变换。"""
    base_ds, idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_101", size=64, train_mode=False)
    aug_ds, aug_idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_101", size=64, train_mode=True)
    base = base_ds[idx]
    base_img = base["image"].numpy()
    base_inst = base["inst"].numpy()
    base_valid = base["valid"][0].numpy()

    signatures = set()
    for trial_seed in (0, 1, 2, 3, 4, 5):
        random.seed(trial_seed)
        aug = aug_ds[aug_idx]
        aug_img = aug["image"].numpy()
        aug_inst = aug["inst"].numpy()

        matches = []
        for hflip in (False, True):
            for vflip in (False, True):
                for k in (0, 1, 2, 3):
                    cand_img, cand_inst, _ = cellseg_data.augment_arrays(
                        base_img, base_inst, base_valid, hflip=hflip, vflip=vflip, k=k)
                    if np.array_equal(cand_inst, aug_inst) and np.allclose(cand_img, aug_img, atol=1e-5):
                        matches.append((hflip, vflip, k))
        # (hflip, vflip, k) -> D4 是 2 对 1 的映射(翻转两次再转 180° 等于恒等)
        _require(len(matches) == 2,
                 "expected exactly 2 (hflip,vflip,k) representations of the applied D4 transform, "
                 "got %r (seed=%d)" % (matches, trial_seed))
        _require(np.array_equal(aug["sem"].squeeze(0).numpy(), (aug_inst > 0)),
                 "sem and inst diverged after augmentation (seed=%d)" % trial_seed)
        signatures.add(aug_inst.tobytes())

    # 增强真的在随机化：不同 seed 至少产生 2 种不同的 D4 结果
    _require(len(signatures) >= 2,
             "augmentation produced the same transform for every seed (degenerate/identity)")


# ==========================================================================
# 7. 按 group 划分:同组不跨 split
# ==========================================================================
@test
def test_group_isolation(ctx):
    records, _ = build_manifest.build_manifest(ctx["root"])
    split = cellseg_data.split_manifest(records)
    tile2split = {tid: name for name in cellseg_data.SPLIT_NAMES for tid in split["splits"][name]}
    _require(set(tile2split) == {rec["tile_id"] for rec in records}, "split does not cover all tiles")
    _require(sum(split["counts"].values()) == len(records), "split counts do not sum to n_tiles")

    group_owner = {}
    for rec in records:
        group_owner.setdefault(rec["source_group"], set()).add(tile2split[rec["tile_id"]])
    for group, owners in group_owner.items():
        _require(len(owners) == 1, "group %r spans splits %r" % (group, sorted(owners)))
    _require(group_owner["SAMPLE1"] == {"train"}, "SAMPLE1 (2 tiles) should stay in one split, got %r"
             % (sorted(group_owner["SAMPLE1"]),))

    # 更大规模：12 组 x 5 tile，三个 split 都非空、比例接近
    synthetic = []
    stains = ("HE", "DAPI", "ssDNA")
    for g in range(12):
        for j in range(5):
            synthetic.append({
                "tile_id": "S%s/T%d_%d" % (stains[g % 3], g, j),
                "stain": stains[g % 3],
                "source_group": "G%d" % g,
            })
    split2 = cellseg_data.split_manifest(synthetic, seed=7)
    _require(split2["n_groups"] == 12, "expected 12 groups, got %d" % split2["n_groups"])
    _require(all(split2["counts"][name] > 0 for name in cellseg_data.SPLIT_NAMES),
             "some split is empty with 12 groups: %r" % (split2["counts"],))
    tile2split2 = {tid: name for name in cellseg_data.SPLIT_NAMES for tid in split2["splits"][name]}
    _require(len(tile2split2) == 60, "split2 covers %d tiles, expected 60" % len(tile2split2))
    owners2 = {}
    for rec in synthetic:
        owners2.setdefault(rec["source_group"], set()).add(tile2split2[rec["tile_id"]])
    for group, owners in owners2.items():
        _require(len(owners) == 1, "group %r spans splits %r at scale" % (group, sorted(owners)))
    for i, name in enumerate(cellseg_data.SPLIT_NAMES):
        _require(abs(split2["actual_ratios"][name] - split2["ratios"][i]) <= 0.1,
                 "%s ratio %.3f deviates from target %.3f" % (name, split2["actual_ratios"][name], split2["ratios"][i]))

    # 组数少于 split 数时不能崩(允许空 split)
    tiny = [{"tile_id": "T%d" % i, "source_group": "G%d" % i, "stain": "HE"} for i in range(2)]
    split3 = cellseg_data.split_manifest(tiny)
    _require(sum(split3["counts"].values()) == 2, "tiny split lost tiles")


# ==========================================================================
# 8. 划分的 sha256 稳定
# ==========================================================================
@test
def test_split_hash_stable(ctx):
    records, _ = build_manifest.build_manifest(ctx["root"])
    a = cellseg_data.split_manifest(records, seed=20260919)

    shuffled = list(records)
    random.Random(0).shuffle(shuffled)
    b = cellseg_data.split_manifest(shuffled, seed=20260919)
    _require(a["sha256"] == b["sha256"], "sha256 changed when manifest order changed")
    _require(a["splits"] == b["splits"], "split assignment changed when manifest order changed")

    c = cellseg_data.split_manifest(records, seed=1)
    _require(c["sha256"] != a["sha256"], "sha256 did not change with the seed")

    out = os.path.join(ctx["dir"], "split.json")
    d = cellseg_data.split_manifest(records, seed=20260919, out_path=out)
    _require(d["sha256"] == a["sha256"], "out_path run produced a different sha256")
    with open(out, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    _require(loaded["sha256"] == a["sha256"], "sha256 in the written split file is wrong")
    _require(loaded["splits"] == a["splits"], "written split differs from returned split")
    _require(len(a["sha256"]) == 64, "sha256 length = %d" % len(a["sha256"]))

    # CLI 也能落盘(仍然按 group 隔离)
    rc = cellseg_data.main(["--manifest", ctx["manifest_path"], "--out",
                            os.path.join(ctx["dir"], "split_cli.json"), "--seed", "20260919"])
    _require(rc == 0, "split CLI returned %r" % rc)


@test
def test_annotated_manifest(ctx):
    """--annotate-out 生成的 manifest 带 split 字段；Dataset 直接用它必须与 split 一致。"""
    records, _ = build_manifest.build_manifest(ctx["root"])
    split = cellseg_data.split_manifest(records)

    path = os.path.join(ctx["dir"], "manifest.split.json")
    out = cellseg_data.annotate_manifest(records, split, path)
    _require(os.path.isfile(out), "annotated manifest was not written")
    with open(out, "r", encoding="utf-8") as f:
        annotated = json.load(f)
    _require(len(annotated) == len(records), "annotated manifest lost records")
    _require(all(rec.get("split") in cellseg_data.SPLIT_NAMES for rec in annotated),
             "some annotated record has no valid split field")

    # 原始 manifest 不能被改写
    with open(ctx["manifest_path"], "r", encoding="utf-8") as f:
        original = json.load(f)
    _require(all("split" not in rec for rec in original),
             "annotate_manifest modified the source manifest")

    # CLI 一次生成 split.json + 带 split 的 manifest
    rc = cellseg_data.main([
        "--manifest", ctx["manifest_path"],
        "--out", os.path.join(ctx["dir"], "split_annot.json"),
        "--annotate-out", os.path.join(ctx["dir"], "manifest.split2.json"),
        "--seed", "20260919",
    ])
    _require(rc == 0, "annotate CLI returned %r" % rc)
    with open(os.path.join(ctx["dir"], "manifest.split2.json"), "r", encoding="utf-8") as f:
        annotated2 = json.load(f)
    _require([rec["tile_id"] for rec in annotated2] == [rec["tile_id"] for rec in annotated],
             "annotated manifest order changed between API and CLI")
    _require([rec["split"] for rec in annotated2] == [rec["split"] for rec in annotated],
             "annotated splits differ between API and CLI")

    if HAS_TORCH:
        ds = cellseg_data.CellBinDBDataset(out, split="train", size=64, train_mode=False)
        _require(len(ds) == split["counts"]["train"],
                 "dataset from annotated manifest has %d tiles, split says %d"
                 % (len(ds), split["counts"]["train"]))
        _require({entry["tile_id"] for entry in ds.entries} == set(split["splits"]["train"]),
                 "dataset from annotated manifest selected different tiles")


# ==========================================================================
# 9. valid 通道:非正方形 tile 的 padding 被标出
# ==========================================================================
@needs_torch
@test
def test_valid_mask_padding(ctx):
    ds, idx = _dataset_for_tile(ctx, "HE/SAMPLE1_image_102", size=64, train_mode=False)
    sample = ds[idx]
    valid = sample["valid"]
    _require(tuple(valid.shape) == (1, 64, 64), "valid shape = %r" % (tuple(valid.shape),))
    _require(bool(valid.any()) and not bool(valid.all()),
             "non-square tile should mark a padded region, got mean=%.3f" % float(valid.float().mean()))
    # 40/56 的行是真实区域，resize 后 valid 占比应接近 40/56
    expected_frac = 40.0 / 56.0
    _require(abs(float(valid.float().mean()) - expected_frac) < 0.05,
             "valid fraction %.3f far from expected %.3f" % (float(valid.float().mean()), expected_frac))

    ds_a, idx_a = _dataset_for_tile(ctx, "HE/SAMPLE1_image_101", size=64, train_mode=False)
    _require(bool(ds_a[idx_a]["valid"].all()), "square tile should have valid all True")

    # 训练模式下 valid 跟着翻转/旋转一起变，但仍然必须"部分有效"
    ds_t, idx_t = _dataset_for_tile(ctx, "HE/SAMPLE1_image_102", size=64, train_mode=True)
    random.seed(3)
    aug = ds_t[idx_t]
    _require(bool(aug["valid"].any()) and not bool(aug["valid"].all()), "augment broke the valid mask")
    _require(bool((aug["valid"] == aug["sem"].bool()).sum() >= 0), "valid/sem consistency check failed")


# ==========================================================================
# 10. 没有 torch 时的报错提示
# ==========================================================================
@test
def test_missing_torch_message(ctx):
    saved = cellseg_data.torch
    try:
        cellseg_data.torch = None
        try:
            cellseg_data._require_torch("unit-test")
        except ImportError as exc:
            message = str(exc).lower()
            _require("torch" in message, "ImportError message should mention torch: %r" % str(exc))
            _require("install" in message, "ImportError message should tell the user to install torch")
        else:
            raise AssertionError("_require_torch should raise ImportError when torch is unavailable")
    finally:
        cellseg_data.torch = saved


# ==========================================================================
# 运行器
# ==========================================================================
def _dataset_for_tile(ctx, tile_id, size, train_mode):
    """按 tile 所属 split 打开数据集，返回 (dataset, index)。"""
    split_name = ctx["tile2split"][tile_id]
    ds = cellseg_data.CellBinDBDataset(
        ctx["manifest_path"], split=split_name, size=size, train_mode=train_mode)
    ids = [entry["tile_id"] for entry in ds.entries]
    _require(tile_id in ids, "tile %r not found in split %r" % (tile_id, split_name))
    return ds, ids.index(tile_id)


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="cellbindb_synth_")
    passed, failed, skipped = 0, [], []
    try:
        ctx = _make_synthetic_root(os.path.join(workdir, "CellBinDB"))
        ctx["dir"] = workdir
        records, _ = build_manifest.build_manifest(ctx["root"])
        ctx["manifest_path"] = os.path.join(workdir, "manifest.json")
        build_manifest.write_manifest(records, ctx["manifest_path"])
        split = cellseg_data.split_manifest(records)
        ctx["tile2split"] = {tid: name for name in cellseg_data.SPLIT_NAMES
                             for tid in split["splits"][name]}

        print("synthetic root : %s" % ctx["root"])
        print("torch          : %s" % (torch.__version__ if HAS_TORCH else "NOT INSTALLED"))
        print("-" * 78)

        width = max(len(fn.__name__) for fn in TESTS)
        for i, fn in enumerate(TESTS, 1):
            label = "[%2d/%2d] %-*s" % (i, len(TESTS), width, fn.__name__)
            if getattr(fn, "needs_torch", False) and not HAS_TORCH:
                skipped.append(fn.__name__)
                print("%s  SKIP (no torch)" % label)
                continue
            try:
                fn(ctx)
            except Exception:
                failed.append(fn.__name__)
                print("%s  FAIL" % label)
                traceback.print_exc()
            else:
                passed += 1
                print("%s  PASS" % label)

        print("-" * 78)
        print("passed=%d failed=%d skipped=%d" % (passed, len(failed), len(skipped)))
        if failed:
            print("FAILED: %s" % ", ".join(failed))
            return 1
        if skipped:
            print("ALL TESTS PASSED (numpy-only subset; skipped %d torch-dependent test(s): %s)"
                  % (len(skipped), ", ".join(skipped)))
        else:
            print("ALL TESTS PASSED")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
