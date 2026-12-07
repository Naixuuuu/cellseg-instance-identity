"""训练目标:实例掩膜 -> 语义 / 边界 / 15 类窗口划分标签。

三条硬规则(唯一口径)
--------------------
1. **只用"标签值是否相等",绝不用标签数值的大小。**
   CellBinDB 的实例掩膜前景标签最小值实测全部 = 2、最大 5,501(`模块规格` §4.1),
   任何拿 ID 数值做阈值/排序/相减的写法都是错的。本文件的每个函数都只做
   `==` / `!=`,因此对实例 ID 的任意重编号不变。
2. **边界带由相邻标签不等导出**(§空缺 5 "由实例掩膜按相等性导出的边界带"),
   与实例面积、ID 大小无关。
3. **窗口划分标签必须落在 `gfb_module.PARTITIONS` 的枚举顺序上**(与
   `gfb_partitions.PARTITIONS` 逐项相同,import 时断言)。匹配方式是
   **label tuple 匹配**(把窗口内 4 个实例 ID 压成 first-occurrence 的 restricted
   growth string,再到表里查),**不自己重排类别**。

格子 / 窗口的约定(与 1/4 特征图对齐)
------------------------------------
* 网络下采样 1/s ⇔ 掩膜聚合 A = s(输入图与掩膜同分辨率,见 §四 的 2026-09 更正),
  所以接到 1/4 时 `stride=4`,一个格子 = 4×4 像素,一个窗口 = 2×2 个格子。
* 格子取 A×A 内的**多数实例**(只在**前景像素**里数;全背景格记 0)。
* 一个格子里出现 ≥2 个不同实例 => `mixed`,该格"属于哪个实例"无定义。
* **可用窗口** = 窗口内每格都在前景内 **且** 不 mixed(§四 的定义)。
  不可用窗口一律写 `IGNORE_INDEX = -100`,供 `torch.nn.functional.cross_entropy`
  的 `ignore_index` 直接忽略。
* 格子网格取 `H//stride`、`W//stride`,**丢弃右侧/下侧不足一个格子的余数**;
  因此要求 H、W 能被 stride 整除(上游 1/4 特征图 = H/4,窗口数 = H/4-1,
  与 H//4-1 一致)。

形状:所有函数都接受 (B,H,W) 或单个 (H,W) 的整型张量(或可转成张量的 ndarray)。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- audit import
_AUDIT_DIR = Path(__file__).resolve().parent.parent / "audit"
if str(_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(_AUDIT_DIR))

try:
    from gfb_module import N_CLASSES, PARTITIONS, WINDOW_OFFSETS  # noqa: E402
    from gfb_partitions import PARTITIONS as _PARTITIONS_REF  # noqa: E402
except ImportError as exc:  # pragma: no cover - only on a broken checkout
    raise ImportError(
        "cannot import GFB partition tables from %s" % _AUDIT_DIR
    ) from exc

# 窗口内 4 个格子的读取顺序必须与 GFB 的 WINDOW_OFFSETS 一致,否则"喂给网络的
# 窗口"和"监督它的标签"会错位一格,而且完全静默。
if tuple(WINDOW_OFFSETS) != ((0, 0), (0, 1), (1, 0), (1, 1)):  # pragma: no cover
    raise RuntimeError(
        "WINDOW_OFFSETS changed to %r; targets.instance_to_window_class reads the "
        "window in raster order (0,0),(0,1),(1,0),(1,1) and would be misaligned"
        % (tuple(WINDOW_OFFSETS),)
    )

# 两个文件必须给出同一张表、同一顺序;不一致就说明有人改过枚举,必须当场炸。
if list(PARTITIONS) != list(_PARTITIONS_REF):
    raise RuntimeError(
        "gfb_module.PARTITIONS and gfb_partitions.PARTITIONS disagree -- "
        "the canonical class order is broken"
    )
if N_CLASSES != 15:  # pragma: no cover
    raise RuntimeError("expected 15 partition classes, got %d" % N_CLASSES)

__all__ = [
    "IGNORE_INDEX",
    "N_CLASSES",
    "instance_to_semantic",
    "instance_to_boundary",
    "instance_to_cell_labels",
    "instance_to_window_class",
    "partition_constraint_masks",
    "instance_to_boundary_batch",
    "instance_to_window_class_batch",
]

IGNORE_INDEX = -100  # torch CE / nll_loss 的 ignore_index

# 4 个格子的 first-occurrence 标签 (l0,l1,l2,l3) 以 4 进制拼成 8 bit 码,
# 再映射到 PARTITIONS 里的类别下标。l0 恒为 0。
_CODE_TO_CLASS = torch.full((256,), -1, dtype=torch.long)
for _idx, _p in enumerate(PARTITIONS):
    _code = _p[0] * 64 + _p[1] * 16 + _p[2] * 4 + _p[3]
    if _CODE_TO_CLASS[_code] != -1:  # pragma: no cover
        raise RuntimeError("duplicate partition code %d" % _code)
    _CODE_TO_CLASS[_code] = _idx
if int((_CODE_TO_CLASS >= 0).sum()) != N_CLASSES:  # pragma: no cover
    raise RuntimeError("partition code table is not a bijection")
del _idx, _p, _code


# ---------------------------------------------------------------- helpers
def _as_batched(inst) -> torch.Tensor:
    """(H,W) 或 (B,H,W) 的整型实例掩膜 -> (B,H,W) 的 long 张量。"""
    x = inst if isinstance(inst, torch.Tensor) else torch.as_tensor(inst)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError("instance mask must be (H,W) or (B,H,W), got %r" % (tuple(x.shape),))
    if x.is_floating_point():
        raise TypeError(
            "instance mask must have an integer dtype (labels are IDs, not intensities); "
            "got %s" % x.dtype
        )
    if x.dtype == torch.bool:
        raise TypeError("instance mask must be integer labels, got bool")
    return x.to(torch.long)


# ---------------------------------------------------------------- semantic
def instance_to_semantic(inst) -> torch.Tensor:
    """实例掩膜 -> 前景并集 (B,1,H,W) float{0,1}。

    前景 = `label > 0`。这是语义头的监督来源(§空缺 5:BCE + Dice,
    监督来自实例掩膜的**前景并集**)。仍然只用"是否为背景"这一相等性,
    与前景实例 ID 的具体数值无关。
    """
    x = _as_batched(inst)
    fg = (x > 0).to(torch.float32).unsqueeze(1)  # (B,1,H,W)
    return fg


# ---------------------------------------------------------------- boundary
def instance_to_boundary(
    inst,
    width: int = 1,
    include_background: bool = True,
    stride: int = 1,
    connectivity: int = 4,
) -> torch.Tensor:
    """实例掩膜 -> 边界带 (B,1,H/stride,W/stride) float{0,1}。

    边界 = **存在相邻像素、其标签与自身不相等** 的像素(关系对称,所以
    接触双方的像素都会被标上)。只用 `!=`,与标签数值大小无关。

    Args:
        width: 边界带半宽,`width=1` 表示只标"与异标签像素直接相邻"的那一圈;
               `width>1` 用 8 邻域方形核膨胀 `width-1` 次(每侧各扩 width-1 像素)。
        include_background:
            True(默认): 前景 vs 背景的轮廓也算边界(即细胞外轮廓);
            False: 只保留**实例与实例之间**的接触边界(前景-前景且标签不等)。
        stride: 下采样倍数,默认 1 = 全分辨率。**训练边界头时用 stride=4**:
                边界头在 1/4 尺度输出,而边界带是离散量,不能用双线性插值缩;
                这里用 max-pool 聚合(块内只要有一个边界像素,该格子就是边界),
                与 §空缺 4"离散量不参与插值"的口径一致。
        connectivity: 4 或 8。
                4(默认)= 标准 4 邻域边界;两实例只在**角上**相接时,接触点附近的
                像素可能不被标出(但界面本身几乎总会由某个 4 邻域对体现出来)。
                8 = 与 GFB 的 K4 读法一致(对角也算相邻),会把角接触的 4 个角像素
                一并标出,边界带在拐角处更厚。对角相接是本项目实测最大的失败模式
                (232 张图 / 6,448 实例),若要让边界头也覆盖它,用 8。

    说明:§空缺 5 只写"由实例掩膜按相等性导出的边界带",没有规定连通性与是否含
    外轮廓;两种取法都自洽,取决于 §空缺 4 里"种子区 = 前景 AND NOT 边界带"
    想要多厚的种子。默认(4 邻域 + 含外轮廓)在 1/4 尺度上正样本较多。
    """
    if width < 1:
        raise ValueError("width must be >= 1, got %r" % (width,))
    if stride < 1:
        raise ValueError("stride must be >= 1, got %r" % (stride,))
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8, got %r" % (connectivity,))
    x = _as_batched(inst)
    b, h, w = x.shape
    edge = torch.zeros((b, 1, h, w), dtype=torch.bool, device=x.device)

    fg = x > 0
    # 水平相邻对 (i, i+1)
    if w >= 2:
        dh = x[:, :, 1:] != x[:, :, :-1]
        if not include_background:
            dh = dh & fg[:, :, 1:] & fg[:, :, :-1]
        edge[:, 0, :, :-1] |= dh
        edge[:, 0, :, 1:] |= dh
    # 垂直相邻对 (i, i+down)
    if h >= 2:
        dv = x[:, 1:, :] != x[:, :-1, :]
        if not include_background:
            dv = dv & fg[:, 1:, :] & fg[:, :-1, :]
        edge[:, 0, :-1, :] |= dv
        edge[:, 0, 1:, :] |= dv
    # 两对对角(K4 读法)
    if connectivity == 8 and h >= 2 and w >= 2:
        dd1 = x[:, :-1, :-1] != x[:, 1:, 1:]
        dd2 = x[:, :-1, 1:] != x[:, 1:, :-1]
        if not include_background:
            dd1 = dd1 & fg[:, :-1, :-1] & fg[:, 1:, 1:]
            dd2 = dd2 & fg[:, :-1, 1:] & fg[:, 1:, :-1]
        edge[:, 0, :-1, :-1] |= dd1
        edge[:, 0, 1:, 1:] |= dd1
        edge[:, 0, :-1, 1:] |= dd2
        edge[:, 0, 1:, :-1] |= dd2

    band = edge.to(torch.float32)
    if width > 1:
        r = width - 1
        band = F.max_pool2d(band, kernel_size=2 * r + 1, stride=1, padding=r)
    if stride > 1:
        # 块内任一像素是边界 -> 该格子是边界;余数行/列丢弃(与格子网格一致)
        band = F.max_pool2d(band, kernel_size=stride, stride=stride)
    return band


# ---------------------------------------------------------------- cells
def instance_to_cell_labels(inst, stride: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """实例掩膜 -> 格子级"多数实例标签" (B,Hc,Wc) 与 mixed 掩膜 (B,Hc,Wc)。

    每个格子 = stride×stride 像素。取格内**前景像素**的众数实例 ID:
      * 全背景格 -> 标签 0(空);
      * 格内出现 ≥2 个不同实例 -> `mixed=True`(众数解析成什么值都不影响标签,
        因为任何含 mixed 格的窗口都会被判为不可用,见 `instance_to_window_class`);
      * 因此本函数对实例 ID 的任意重编号不变,也不依赖 ID 数值大小。

    Args:
        stride: 掩膜聚合 A(接 1/4 特征图时 A = 4,见模块 docstring)

    Returns:
        (label (B,Hc,Wc) long, mixed (B,Hc,Wc) bool),  Hc = H//stride, Wc = W//stride
    """
    if stride < 1:
        raise ValueError("stride must be >= 1, got %r" % (stride,))
    x = _as_batched(inst)
    b, h, w = x.shape
    hc, wc = h // stride, w // stride
    if hc == 0 or wc == 0:
        raise ValueError(
            "image %dx%d is smaller than one %dx%d cell" % (h, w, stride, stride)
        )

    v = x[:, : hc * stride, : wc * stride].reshape(b, hc, stride, wc, stride)
    v = v.permute(0, 1, 3, 2, 4).reshape(b, hc * wc, stride * stride)  # (B,N,A*A)

    # 排序后做游程编码:背景(0)排在最前,天然被排除在"前景众数"之外
    vs, _ = torch.sort(v, dim=-1)
    is_start = torch.ones_like(vs, dtype=torch.bool)
    is_start[..., 1:] = vs[..., 1:] != vs[..., :-1]
    run_id = torch.cumsum(is_start.to(torch.long), dim=-1) - 1
    run_cnt = torch.zeros_like(vs)
    run_cnt.scatter_add_(-1, run_id, torch.ones_like(vs))

    fg = vs > 0
    n_distinct = (is_start & fg).sum(dim=-1)                 # 格内前景实例数
    counts = run_cnt.masked_fill(~fg, -1)                    # 背景段不参与众数
    _, best_at = counts.max(dim=-1)                          # 最大计数所在位置
    label = vs.gather(-1, best_at.unsqueeze(-1)).squeeze(-1)  # 该位置的实例 ID
    label = torch.where(n_distinct > 0, label, torch.zeros_like(label))
    mixed = n_distinct > 1

    return label.reshape(b, hc, wc), mixed.reshape(b, hc, wc)


# ---------------------------------------------------------------- windows
def instance_to_window_class(
    inst,
    stride: int = 4,
    min_instances: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """实例掩膜 -> 每个 2×2 窗口的 15 类划分标签 + 有效掩膜。

    窗口按格子网格(步长 1 个格子)滑动,所以输出比格子网格各少 1;
    窗口内 4 格按光栅序读:`[ (r,c), (r,c+1), (r+1,c), (r+1,c+1) ]`,
    与 `gfb_module.WINDOW_OFFSETS` 完全一致。

    类别 = `PARTITIONS` 里与该窗口 **相等性模式** 相同的那个划分的下标。
    例:实例 ID (7,7,9,7) -> first-occurrence 标签 (0,0,1,0) -> 查表得到下标。

    Args:
        stride:        格子边长 A(接 1/4 特征图时 A = 4)
        min_instances: 1(默认)= "可用窗口"即可,允许四格同实例(类别 0);
                       2 = 只保留"信息性窗口"(≥2 个不同实例),用于消融/统计。

    Returns:
        (class (B,Hc-1,Wc-1) long, valid (B,Hc-1,Wc-1) bool)
        不可用窗口的 class 写 `IGNORE_INDEX = -100`;**valid 为 False 的位置
        class 一定是 -100**(反过来也成立),下游直接用 `ignore_index=-100`。
        若 Hc<2 或 Wc<2(图太小、切不出窗口),返回 (B,0,0) 的两个空张量,
        下游"该图跳过 GFB 两项损失"的分支因此不需要特判。
    """
    if min_instances < 1:
        raise ValueError("min_instances must be >= 1, got %r" % (min_instances,))
    cell, mixed = instance_to_cell_labels(inst, stride=stride)
    b, hc, wc = cell.shape
    device = cell.device

    if hc < 2 or wc < 2:
        empty_cls = torch.full((b, 0, 0), IGNORE_INDEX, dtype=torch.long, device=device)
        empty_val = torch.zeros((b, 0, 0), dtype=torch.bool, device=device)
        return empty_cls, empty_val

    v0 = cell[:, :-1, :-1]
    v1 = cell[:, :-1, 1:]
    v2 = cell[:, 1:, :-1]
    v3 = cell[:, 1:, 1:]
    m0 = mixed[:, :-1, :-1]
    m1 = mixed[:, :-1, 1:]
    m2 = mixed[:, 1:, :-1]
    m3 = mixed[:, 1:, 1:]

    # first-occurrence 标签(RGS):l0 == 0,后面每格取"已见到的第几个不同值"
    zero = torch.zeros_like(v0)
    l1 = (v1 != v0).to(torch.long)
    l2 = torch.where(v2 == v0, zero, torch.where(v2 == v1, l1, 1 + l1))
    l3 = torch.where(
        v3 == v0,
        zero,
        torch.where(
            v3 == v1,
            l1,
            torch.where(v3 == v2, l2, 1 + torch.maximum(l1, l2)),
        ),
    )
    code = l1 * 16 + l2 * 4 + l3                       # l0 恒为 0
    class_idx = _CODE_TO_CLASS.to(device)[code]

    in_fg = (v0 > 0) & (v1 > 0) & (v2 > 0) & (v3 > 0)
    not_mixed = ~(m0 | m1 | m2 | m3)
    n_grp = torch.stack([zero, l1, l2, l3], dim=-1).max(dim=-1).values + 1
    valid = in_fg & not_mixed & (n_grp >= min_instances)

    cls = torch.where(valid, class_idx, torch.full_like(class_idx, IGNORE_INDEX))
    return cls, valid

from gfb_partitions import ALL_PAIRS  # noqa: E402

_PARTITION_RELATIONS = torch.tensor(
    [[p[a] == p[b] for a, b in ALL_PAIRS] for p in _PARTITIONS_REF], dtype=torch.bool
)


@torch.no_grad()
def partition_constraint_masks(inst, valid=None, stride: int = 4):
    """Return old complete classes plus known K4 relations and their allowed classes.

    A cell's support is the set of positive IDs among valid native input pixels.
    Two pure cells give equality. Two nonempty, disjoint supports give inequality.
    All other relations are unknown. Unknown y bits are filled with False.
    """
    x = _as_batched(inst)
    if valid is not None:
        mask = torch.as_tensor(valid, device=x.device, dtype=torch.bool)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.shape != x.shape:
            raise ValueError(f"valid mask shape {mask.shape} != instance shape {x.shape}")
        x = x.masked_fill(~mask, 0)
    full_class, _ = instance_to_window_class(x, stride=stride)
    b, h, w = x.shape
    rows, cols = h // stride, w // stride
    if rows < 2 or cols < 2:
        empty = x.new_zeros((b, len(ALL_PAIRS), 0, 0), dtype=torch.bool)
        return full_class, empty, empty.clone(), x.new_ones((b, N_CLASSES, 0, 0), dtype=torch.bool)

    pixels = (x[:, :rows*stride, :cols*stride].reshape(b, rows, stride, cols, stride)
              .permute(0, 1, 3, 2, 4).reshape(b, rows, cols, stride * stride))
    positive = pixels > 0
    max_id = pixels.max(dim=-1).values
    nonempty = max_id > 0
    pure = nonempty & ~(positive & (pixels != max_id.unsqueeze(-1))).any(dim=-1)

    def slots(z):
        return (z[:, :-1, :-1], z[:, :-1, 1:], z[:, 1:, :-1], z[:, 1:, 1:])

    ids, fg_slots, pure_slots = slots(max_id), slots(nonempty), slots(pure)
    pixel_slots = slots(pixels)
    known = x.new_zeros((b, len(ALL_PAIRS), rows-1, cols-1), dtype=torch.bool)
    y = torch.zeros_like(known)
    for k, (a, c) in enumerate(ALL_PAIRS):
        both_pure = pure_slots[a] & pure_slots[c]
        uncertain = fg_slots[a] & fg_slots[c] & ~both_pure
        a_support = pixel_slots[a][uncertain]
        c_support = pixel_slots[c][uncertain]
        disjoint = torch.empty(a_support.shape[0], dtype=torch.bool, device=x.device)
        # Bound the pairwise comparison buffer even for dense mixed masks.
        chunk = max(1, 2**19 // (stride ** 4))
        for start in range(0, len(a_support), chunk):
            left = a_support[start:start+chunk].unsqueeze(-1)
            right = c_support[start:start+chunk].unsqueeze(-2)
            overlap = ((left == right) & (left > 0)).flatten(1).any(dim=1)
            disjoint[start:start+chunk] = ~overlap
        known[:, k] = both_pure
        known[:, k][uncertain] = disjoint
        y[:, k] = both_pure & (ids[a] == ids[c])

    table = _PARTITION_RELATIONS.to(x.device)
    allowed = x.new_ones((b, N_CLASSES, rows-1, cols-1), dtype=torch.bool)
    for k in range(len(ALL_PAIRS)):
        allowed &= (~known[:, k:k+1]) | (y[:, k:k+1] == table[None, :, k, None, None])
    return full_class, known, y, allowed


# ---------------------------------------------------------------- 调用点兼容层
# `train.py`(另一位同事写的)按以下两种形状调用目标函数:
#     bnd_t  = targets.instance_to_boundary_batch(inst);  boundary_loss(bnd, bnd_t.unsqueeze(1))
#     gt_cls = targets.instance_to_window_class_batch(inst); partition_loss(class_prob, gt_cls)
# 即:边界带**不带通道维**、窗口类别**只返回类别张量**。
# 下面两个薄转发只是为了对齐这两个调用点,新代码请直接用上面带完整参数的版本。
def instance_to_boundary_batch(inst, stride: int = 4, **kwargs) -> torch.Tensor:
    """(B,H,W) -> (B,H/stride,W/stride) 的边界带(**无通道维**,调用方自己 unsqueeze)。"""
    return instance_to_boundary(inst, stride=stride, **kwargs).squeeze(1)


def instance_to_window_class_batch(inst, stride: int = 4, **kwargs) -> torch.Tensor:
    """(B,H,W) -> (B,h,w) long 窗口类别(无效 = -100),丢掉 valid 掩膜。

    丢掉掩膜意味着调用方拿不到"哪些窗口有效";若要用 `consistency_loss(valid_win=...)`
    或按有效性统计,请直接用 `instance_to_window_class`。
    """
    cls, _valid = instance_to_window_class(inst, stride=stride, **kwargs)
    return cls

def instance_to_center(inst, stride: int = 4, sigma: float = 1.0):
    """(B,H,W) instance ids -> (B,1,Hc,Wc) Gaussian centre heatmap.

    One peak per instance at its centroid, placed on the stride grid and blurred
    with a small Gaussian so that a local-max detector finds exactly one marker
    per instance. Used by the learned seed head.
    """
    import torch
    import torch.nn.functional as F

    if inst.ndim != 3:
        raise TypeError("instance_to_center expects (B,H,W), got %r" % (tuple(inst.shape),))
    b, h, w = inst.shape
    hc, wc = h // stride, w // stride
    out = torch.zeros(b, 1, hc, wc, device=inst.device, dtype=torch.float32)
    for i in range(b):
        a = inst[i]
        labels = torch.unique(a)
        labels = labels[labels > 0]
        for lb in labels:
            ys, xs = torch.nonzero(a == lb, as_tuple=True)
            iy = int(round(float(ys.float().mean()) / stride))
            ix = int(round(float(xs.float().mean()) / stride))
            if 0 <= iy < hc and 0 <= ix < wc:
                out[i, 0, iy, ix] = 1.0
    if sigma > 0:
        k = int(3 * sigma) | 1
        g = torch.exp(-((torch.arange(k, device=inst.device) - k // 2) ** 2) / (2 * sigma * sigma))
        g = (g / g.sum()).view(1, 1, 1, k)
        out = F.conv2d(F.pad(out, (0, 0, k // 2, k // 2), mode="replicate"), g)
        out = F.conv2d(F.pad(out, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, k, 1))
    return out.clamp(0, 1)
