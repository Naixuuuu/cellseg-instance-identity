#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CellBinDB 数据清单(manifest)构建器。

用法::

    python build_manifest.py --root /home/waas/cellseg/data/CellBinDB \
                             --out  /home/waas/cellseg/work/manifest.json

    # 小规模试跑(只取排序后的前 N 个 tile)
    python build_manifest.py --root ... --out ... --limit 8

要点
----
1. 依赖只有标准库 + numpy + tifffile，**不 import torch / scipy / cv2**，
   因此可以在没有 GPU、没有 torch 的机器上先把清单跑出来。
2. 目录约定(已实测，全库 1,044 个 tile 目录、每目录恰好 3 个文件)::

       CellBinDB/<stain>/<tile>/
           <tile>-img.tif            # 原图，uint8 或 uint16，1 或 3 通道
           <tile>-mask.tif           # 二值语义掩膜 uint8，0/255
           <tile>-instancemask.tif   # 实例标签 uint16，最小标签 2(0 为背景)

3. ``source_group`` 由 tile 名推断，三条正则**逐字复刻**自
   ``cellseg-plan/audit/instance_audit.py::source_group()``。审计脚本把该函数
   作用在 xlsx 的 ``Files`` 列(即"不带扩展名的 tile 名")上并得到 88 个分组；
   这里同样作用在 tile 目录名上，保证与审计、与论文里"88 个来源分组、组级隔离"
   的口径完全一致。不要在本项目里另起一套分组规则。
   全库分组数应恰好为 88；不等于 88 时给出 WARNING，``--strict-groups`` 时直接断言失败。
4. ``n_instances`` = tile 内**去重后的非零标签个数**；``fg_fraction`` =
   ``instancemask > 0`` 的面积占比(与审计脚本同口径，从实例掩膜算，不从语义掩膜算)。
5. 实例标签非连续(最小 2、最大 5501)，清单只记录统计量、不记录标签值；
   下游必须按"标签值是否相等"使用实例掩膜，**绝不能用数值大小**做任何推理。
6. 输出的 JSON 是**列表**，每条 11 个字段，顺序固定(便于 diff)；路径写成绝对路径
   (清单在数据所在的机器上生成，训练时直接可用)。

字段说明::

    tile_id       "<stain>/<tile>"，全库唯一
    stain         染色目录名(HE / DAPI / ssDNA / mIF / 10×Genomics_HE / 10×Genomics_DAPI)
    source_group  来源分组(组级隔离划分用)
    img / mask / instancemask   三个 tif 的绝对路径
    h, w          实例掩膜(与原图同分辨率)的高、宽
    n_instances   非零标签个数
    fg_fraction   前景(instancemask > 0)面积占比
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import tifffile

# --------------------------------------------------------------------------
# 与数据事实绑定的常量(来自实测，不要凭感觉改)
# --------------------------------------------------------------------------
IMG_SUFFIX = "-img.tif"
MASK_SUFFIX = "-mask.tif"
INST_SUFFIX = "-instancemask.tif"
EXPECTED_GROUPS = 88
EXPECTED_TILES = 1044
KNOWN_STAINS = (
    "10\u00d7Genomics_DAPI",  # "10×Genomics_DAPI"
    "10\u00d7Genomics_HE",    # "10×Genomics_HE"
    "DAPI",
    "HE",
    "mIF",
    "ssDNA",
)

FIELDS = (
    "tile_id",
    "stain",
    "source_group",
    "img",
    "mask",
    "instancemask",
    "h",
    "w",
    "n_instances",
    "fg_fraction",
)


# --------------------------------------------------------------------------
# 来源分组:三条正则逐字复刻自 cellseg-plan/audit/instance_audit.py
# --------------------------------------------------------------------------
def source_group(name: str) -> str:
    """由 tile 名推断 source_group(与审计脚本同一口径)。

    复刻自 ``cellseg-plan/audit/instance_audit.py::source_group``:
    审计脚本把它作用在 xlsx 的 ``Files`` 列(不带扩展名的 tile 名)上，全库得 88 组。
    输入必须是**不带扩展名**的 tile 名，例如::

        "HH799998676GI_X7-x11089_y1122_w512_h512"  -> "HH799998676GI_X7"
        "HH799999864GO_W8_44_52"                   -> "HH799999864GO_W8"
        "CytAssist_FFPE_Human_Skin_Melanoma_tissue_image_1074"
                                                   -> "CytAssist_FFPE_Human_Skin_Melanoma_tissue"

    三条规则按顺序匹配，都不中时返回原名(即"一组一 tile")。
    """
    m = re.match(r"^(.+?)-x\d+_y\d+_w\d+_h\d+$", name)
    if m:
        return m.group(1)
    m = re.match(r"^(HH799999864GO_W8)_\d+_\d+$", name)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)_image_\d+$", name)
    if m:
        return m.group(1)
    return name


# --------------------------------------------------------------------------
# tif 头部读取(不解码像素，1,044 个 tile 也很快)
# --------------------------------------------------------------------------
def _hw_from_shape(shape) -> "tuple[int, int]":
    """把 tif 的形状折成 (h, w)，兼容 (H,W) / (H,W,C) / (C,H,W)。"""
    shape = tuple(int(x) for x in shape)
    if len(shape) == 2:
        return shape[0], shape[1]
    if len(shape) == 3:
        if shape[-1] in (1, 3, 4):
            return shape[0], shape[1]
        if shape[0] in (1, 3, 4):
            return shape[1], shape[2]
        return shape[0], shape[1]
    raise ValueError("unsupported tif shape: %r" % (shape,))


def read_image_hw(path: str) -> "tuple[int, int]":
    """只读 tif 头拿原图的 (h, w)，不把整幅图像解码进内存。"""
    with tifffile.TiffFile(path) as tf:
        shape = tf.pages[0].shape
    return _hw_from_shape(shape)


def read_instance_stats(path: str) -> "tuple[int, int, int, float]":
    """读实例掩膜，返回 (h, w, n_instances, fg_fraction)。

    实例掩膜很小(uint16、256×256 / 512×512)，整幅读入即可。
    标签非连续，所以用 ``np.unique`` 数"不同标签值"的个数，而不是 max-min。
    """
    arr = np.asarray(tifffile.imread(path))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError("instance mask must be 2D, got shape %r (%s)" % (arr.shape, path))
    inst = arr.astype(np.int32, copy=False)  # 只为统计，不改变标签取值
    h, w = int(inst.shape[0]), int(inst.shape[1])
    labels = np.unique(inst)
    n_instances = int(labels.size - 1) if labels.size and labels[0] == 0 else int(labels.size)
    fg_fraction = float((inst > 0).mean()) if inst.size else 0.0
    return h, w, n_instances, fg_fraction


# --------------------------------------------------------------------------
# 扫描与逐 tile 记录
# --------------------------------------------------------------------------
def discover_tiles(root: str):
    """扫描 ``<root>/<stain>/<tile>/``，返回 [(stain, tile, tile_dir), ...] (已排序)。

    只认"目录里存在 ``<tile>-instancemask.tif``"的目录为 tile，避免把 README 之类的
    普通目录当成数据；三级以下的目录不递归(与实测结构一致)。
    """
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise NotADirectoryError("root is not a directory: %s" % root)

    tiles = []
    for stain in sorted(os.listdir(root)):
        stain_dir = os.path.join(root, stain)
        if not os.path.isdir(stain_dir):
            continue
        for tile in sorted(os.listdir(stain_dir)):
            tile_dir = os.path.join(stain_dir, tile)
            if not os.path.isdir(tile_dir):
                continue
            if os.path.isfile(os.path.join(tile_dir, tile + INST_SUFFIX)):
                tiles.append((stain, tile, tile_dir))
    tiles.sort(key=lambda x: (x[0], x[1]))
    return root, tiles


def build_record(stain: str, tile: str, tile_dir: str) -> "tuple[dict, list]":
    """构造单个 tile 的清单条目，返回 (record, warnings)。"""
    base = os.path.join(tile_dir, tile)
    paths = {
        "img": base + IMG_SUFFIX,
        "mask": base + MASK_SUFFIX,
        "instancemask": base + INST_SUFFIX,
    }
    missing = [k for k in ("img", "mask", "instancemask") if not os.path.isfile(paths[k])]
    if missing:
        raise FileNotFoundError(
            "missing file(s) for tile %r: %s"
            % (tile, ", ".join(os.path.basename(paths[k]) for k in missing))
        )

    h, w, n_instances, fg_fraction = read_instance_stats(paths["instancemask"])

    warnings = []
    img_h, img_w = read_image_hw(paths["img"])
    if (img_h, img_w) != (h, w):
        warnings.append(
            "shape mismatch: img %dx%d vs instance %dx%d (%s)"
            % (img_h, img_w, h, w, os.path.basename(paths["img"]))
        )
    mask_h, mask_w = read_image_hw(paths["mask"])
    if (mask_h, mask_w) != (h, w):
        warnings.append(
            "shape mismatch: mask %dx%d vs instance %dx%d (%s)"
            % (mask_h, mask_w, h, w, os.path.basename(paths["mask"]))
        )

    record = {
        "tile_id": "%s/%s" % (stain, tile),
        "stain": stain,
        "source_group": source_group(tile),
        "img": paths["img"],
        "mask": paths["mask"],
        "instancemask": paths["instancemask"],
        "h": h,
        "w": w,
        "n_instances": n_instances,
        "fg_fraction": fg_fraction,
    }
    return record, warnings


def build_manifest(root: str, limit: "int | None" = None) -> "tuple[list, dict]":
    """构建清单(纯函数，供 CLI 与单元测试共用)。

    返回 ``(records, info)``；``info`` 里是统计量与告警，便于打印或断言。
    """
    root, tiles = discover_tiles(root)
    if limit is not None:
        limit = int(limit)
        if limit <= 0:
            raise ValueError("--limit must be a positive integer, got %r" % (limit,))
        tiles = tiles[:limit]
    if not tiles:
        raise SystemExit(
            "no tile found under %s (expected <stain>/<tile>/<tile>-instancemask.tif)" % root
        )

    records = []
    warnings = []
    missing = []
    for stain, tile, tile_dir in tiles:
        try:
            rec, warns = build_record(stain, tile, tile_dir)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        records.append(rec)
        warnings.extend(warns)

    groups = {r["source_group"] for r in records}
    shapes = Counter((r["h"], r["w"]) for r in records)
    inst_counts = np.array([r["n_instances"] for r in records], dtype=np.int64)
    fg = np.array([r["fg_fraction"] for r in records], dtype=np.float64)

    info = {
        "root": root,
        "n_tiles": len(records),
        "n_tiles_scanned": len(tiles),
        "n_missing": len(missing),
        "missing": missing,
        "stain_counts": dict(sorted(Counter(r["stain"] for r in records).items())),
        "n_groups": len(groups),
        "groups": sorted(groups),
        "shapes": {"%dx%d" % k: v for k, v in sorted(shapes.items())},
        "instances": {
            "total": int(inst_counts.sum()) if inst_counts.size else 0,
            "min": int(inst_counts.min()) if inst_counts.size else 0,
            "median": float(np.median(inst_counts)) if inst_counts.size else 0.0,
            "max": int(inst_counts.max()) if inst_counts.size else 0,
            "tiles_with_zero_instances": int((inst_counts == 0).sum()),
        },
        "fg_fraction": {
            "min": float(fg.min()) if fg.size else 0.0,
            "median": float(np.median(fg)) if fg.size else 0.0,
            "max": float(fg.max()) if fg.size else 0.0,
        },
        "warnings": warnings,
        "unknown_stains": sorted({r["stain"] for r in records} - set(KNOWN_STAINS)),
    }
    return records, info


def write_manifest(records: list, out_path: str) -> str:
    """把清单写成 UTF-8 JSON 列表(字段顺序固定)；返回绝对路径。"""
    out_path = os.path.abspath(os.path.expanduser(out_path))
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out_path


def print_summary(info: dict, out_path: str, limit: "int | None") -> None:
    """把扫描结果打印成人能看的一页摘要。"""
    print("root          : %s" % info["root"])
    if limit is not None:
        print("limit         : %d (debug run)" % limit)
    print("tiles         : %d / %d scanned" % (info["n_tiles"], info["n_tiles_scanned"]))
    print("stains        : %s" % json.dumps(info["stain_counts"], ensure_ascii=False))
    print("shapes        : %s" % json.dumps(info["shapes"], ensure_ascii=False))
    inst = info["instances"]
    print(
        "instances     : total=%d  per-tile min/median/max = %d / %.1f / %d  zero-instance tiles=%d"
        % (inst["total"], inst["min"], inst["median"], inst["max"], inst["tiles_with_zero_instances"])
    )
    fg = info["fg_fraction"]
    print("fg_fraction   : min=%.4f  median=%.4f  max=%.4f" % (fg["min"], fg["median"], fg["max"]))
    print("source groups : %d (expected %d)" % (info["n_groups"], EXPECTED_GROUPS))
    if info["unknown_stains"]:
        print("WARNING: unknown stain dir(s): %s" % info["unknown_stains"])
    if info["n_missing"]:
        print("WARNING: %d tile(s) skipped because of missing file(s):" % info["n_missing"])
        for msg in info["missing"][:10]:
            print("   - %s" % msg)
        if info["n_missing"] > 10:
            print("   ... (%d more)" % (info["n_missing"] - 10))
    if info["warnings"]:
        print("WARNING: %d shape mismatch warning(s):" % len(info["warnings"]))
        for msg in info["warnings"][:10]:
            print("   - %s" % msg)
        if len(info["warnings"]) > 10:
            print("   ... (%d more)" % (len(info["warnings"]) - 10))
    size_kb = os.path.getsize(out_path) / 1024.0 if os.path.isfile(out_path) else 0.0
    print("wrote         : %s (%.1f KB, %d records)" % (out_path, size_kb, info["n_tiles"]))


def main(argv: "list | None" = None) -> int:
    """CLI 入口；返回进程退出码(0 正常，2 有 tile 因缺文件被跳过)。"""
    ap = argparse.ArgumentParser(
        description="Build a CellBinDB manifest (JSON list) from <root>/<stain>/<tile>/.",
    )
    ap.add_argument("--root", required=True, help="CellBinDB 根目录")
    ap.add_argument("--out", required=True, help="输出 manifest.json 路径")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个 tile(试跑用)")
    ap.add_argument(
        "--expected-groups",
        type=int,
        default=EXPECTED_GROUPS,
        help="期望的 source_group 个数(默认 %d)" % EXPECTED_GROUPS,
    )
    ap.add_argument(
        "--strict-groups",
        action="store_true",
        help="分组数与期望不一致时直接断言失败(默认只打印 WARNING)",
    )
    ap.add_argument("--quiet", action="store_true", help="只打印最终结果")
    args = ap.parse_args(argv)

    records, info = build_manifest(args.root, limit=args.limit)
    out_path = write_manifest(records, args.out)

    if not args.quiet:
        print_summary(info, out_path, args.limit)
    else:
        print("wrote %s (%d records)" % (out_path, len(records)))

    # ---- "是否 88 组"的断言 / 警告 ----
    msg = (
        "source_group count = %d, expected %d (full CellBinDB has %d tiles); "
        "if this is a --limit run, ignore it"
        % (info["n_groups"], args.expected_groups, EXPECTED_TILES)
    )
    if info["n_groups"] != args.expected_groups:
        if args.strict_groups:
            raise AssertionError(msg)
        print("WARNING: " + msg)
    else:
        print("OK: source_group count == %d" % args.expected_groups)

    if info["n_missing"]:
        print("ERROR: %d tile(s) were skipped (missing files); manifest is incomplete" % info["n_missing"])
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
