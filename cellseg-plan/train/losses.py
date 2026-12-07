"""训练损失:语义 / 边界 / 分区(只在第 2 遍)/ 重叠窗口一致性。

唯一口径(架构说明-A2与GFB回路-唯一口径.md)§空缺 5 的训练目标表:

| 头 / 项      | 损失              | 监督来源                       | 何时          |
|--------------|-------------------|--------------------------------|---------------|
| 语义头       | BCE + Dice        | 实例掩膜的前景并集(二值)      | 训练          |
| 边界头       | BCE               | 实例掩膜按**相等性**导出的边界带 | 训练          |
| 染色头(FiLM)| 交叉熵            | 染色标签                       | 仅训练        |
| GFB 分区     | 交叉熵            | 实例掩膜按**相等性**导出的划分 | **只在第 ④ 步** |
| 重叠一致性   | 一致性损失(§空缺 6)| 共享格子对的关系              | 训练          |

两条硬规定(本文件负责在代码里落实):
  * **分区损失只在第 2 遍算。** 第 ② 步不设直接监督,只能通过回路取梯度。
    所以 `partition_loss` 的入参只会是 `aux["class_prob"]`(第 2 遍);
    `partition_loss_from_aux` 把这条规定固定在唯一入口,`aux` 里的
    `class_prob_pass1` 永远不会被它读到。
  * **没有有效窗口的样本跳过 GFB 两项损失。** `partition_loss` 与
    `consistency_loss` 在"全部被 ignore / 没有可比较的窗口对"时返回
    与计算图相连的 0(不是裸 0.0),因此反传不会报错、也不会污染梯度。

所有损失返回**标量张量**;调用方自行加权求和(本文件不写训练循环)。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- audit import
_AUDIT_DIR = Path(__file__).resolve().parent.parent / "audit"
if str(_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(_AUDIT_DIR))

try:
    from gfb_module import ALL_PAIRS, WINDOW_OFFSETS  # noqa: E402
except ImportError as exc:  # pragma: no cover - only on a broken checkout
    raise ImportError(
        "cannot import gfb_module from %s (expected audit/gfb_module.py)" % _AUDIT_DIR
    ) from exc

__all__ = [
    "semantic_loss",
    "boundary_loss",
    "partition_loss",
    "partition_loss_from_aux",
    "consistency_loss",
    # 目标函数的转发(见下),只为对齐 train.py 的调用点
    "instance_to_boundary_batch",
    "instance_to_window_class_batch",
]

# 兼容:`train.py` 从 `losses` 里调 `L.instance_to_boundary_batch(...)` /
# `L.instance_to_window_class_batch(...)`。这两个函数属于 `targets`,这里只做转发,
# 保证全局只有一份实现(不要在 losses 里另写一份)。
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from targets import (  # noqa: E402
    instance_to_boundary_batch,
    instance_to_window_class_batch,
)

# ---------------------------------------------------------------- pair indices
# consistency_loss 依赖"哪个 pair 下标对应哪两个格子"。这个映射由 gfb_module 的
# ALL_PAIRS(窗口内 6 对的顺序)和 WINDOW_OFFSETS(窗口内 4 个位置的光栅序)决定。
# 这里把它算出来并断言,避免上游改了顺序而这里静默错配。
if tuple(WINDOW_OFFSETS) != ((0, 0), (0, 1), (1, 0), (1, 1)):  # pragma: no cover
    raise RuntimeError("WINDOW_OFFSETS changed: %r" % (tuple(WINDOW_OFFSETS),))

_PAIR_INDEX: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(ALL_PAIRS)}
K_HORIZ_TOP = _PAIR_INDEX[(0, 1)]    # 窗口内 (0,0)-(0,1):第 r 行,列 c 与 c+1
K_VERT_LEFT = _PAIR_INDEX[(0, 2)]    # 窗口内 (0,0)-(1,0):第 c 列,行 r 与 r+1
K_DIAG_A = _PAIR_INDEX[(0, 3)]       # 对角 ↘(冗余度 1,不参与一致性)
K_DIAG_B = _PAIR_INDEX[(1, 2)]       # 对角 ↙(冗余度 1,不参与一致性)
K_VERT_RIGHT = _PAIR_INDEX[(1, 3)]   # 窗口内 (0,1)-(1,1):第 c+1 列,行 r 与 r+1
K_HORIZ_BOT = _PAIR_INDEX[(2, 3)]    # 窗口内 (1,0)-(1,1):第 r+1 行,列 c 与 c+1

if (K_HORIZ_TOP, K_VERT_LEFT, K_DIAG_A, K_DIAG_B, K_VERT_RIGHT, K_HORIZ_BOT) != (
    0, 1, 2, 3, 4, 5,
):  # pragma: no cover
    raise RuntimeError(
        "unexpected ALL_PAIRS order %r; consistency_loss assumes the canonical "
        "(0,1),(0,2),(0,3),(1,2),(1,3),(2,3) layout" % (tuple(ALL_PAIRS),)
    )


# ---------------------------------------------------------------- helpers
def _match_binary_shapes(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """把 target 对齐成与 logits 相同的形状(允许 target 少一个通道维)。"""
    if logits.dim() not in (3, 4):
        raise ValueError("logits must be (B,C,H,W) or (B,H,W), got %r" % (tuple(logits.shape),))
    t = target
    if t.dim() == logits.dim() - 1:
        t = t.unsqueeze(1)
    if t.shape != logits.shape:
        raise ValueError(
            "target shape %r does not match logits shape %r"
            % (tuple(t.shape), tuple(logits.shape))
        )
    if t.is_floating_point() != logits.is_floating_point():
        t = t.to(logits.dtype)
    return t


def _soft_dice(logits: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """soft Dice(逐样本算再平均),对 logits 先 sigmoid。梯度平滑可导。"""
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.dim()))
    inter = (p * target).sum(dim=dims)
    denom = p.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def _as_pos_weight(pos_weight, logits: torch.Tensor) -> Optional[torch.Tensor]:
    """float / 标量张量 -> BCEWithLogitsLoss 可用的 pos_weight(1,)。"""
    if pos_weight is None:
        return None
    if isinstance(pos_weight, torch.Tensor):
        pw = pos_weight.to(device=logits.device, dtype=logits.dtype).flatten()
    else:
        pw = torch.tensor([float(pos_weight)], device=logits.device, dtype=logits.dtype)
    if pw.numel() != 1:
        raise ValueError(
            "pos_weight must be a scalar (single boundary channel), got %d values"
            % pw.numel()
        )
    return pw


# ---------------------------------------------------------------- semantic
def semantic_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    pos_weight=None,
    dice_eps: float = 1e-6,
    return_parts: bool = False,
):
    """语义头损失 = BCE(with logits)+ soft Dice(§空缺 5)。

    Args:
        logits: (B,1,H,W) 或 (B,H,W) 的**未过 sigmoid** 输出
        target: 同形状的 {0,1} 前景并集(`targets.instance_to_semantic`)
        bce_weight / dice_weight: 两项权重
        pos_weight: 可选,前景稀疏时给正样本加权(标量)
        return_parts: True 时返回 (total, {"bce":..., "dice":...}),便于日志

    Returns:
        标量张量(或 (标量, dict))
    """
    t = _match_binary_shapes(logits, target)
    bce = F.binary_cross_entropy_with_logits(
        logits, t, pos_weight=_as_pos_weight(pos_weight, logits)
    )
    dice = _soft_dice(logits, t, dice_eps)
    total = bce_weight * bce + dice_weight * dice
    if return_parts:
        return total, {"bce": bce.detach(), "dice": dice.detach()}
    return total


# ---------------------------------------------------------------- boundary
def boundary_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight=None,
    reduction: str = "mean",
) -> torch.Tensor:
    """边界头损失 = BCE(with logits)(§空缺 5:边界头只写 BCE)。

    Args:
        logits: (B,1,H,W) @ 1/4 的边界 logits(未过 sigmoid)
        target: 同形状的边界带(`targets.instance_to_boundary`)
        pos_weight: 正样本权重。边界带在 1/4 尺度上很稀疏(相邻格冗余只有 2),
                    建议按 `neg/pos` 量级给到 2~10,具体值在验证集上定一次。
        reduction: "mean" | "sum" | "none"

    Returns:
        标量张量(reduction != "none" 时)
    """
    t = _match_binary_shapes(logits, target)
    return F.binary_cross_entropy_with_logits(
        logits, t, pos_weight=_as_pos_weight(pos_weight, logits), reduction=reduction
    )


# ---------------------------------------------------------------- partition
def partition_loss(
    class_prob: torch.Tensor,
    gt_class: torch.Tensor,
    ignore_index: int = -100,
    eps: float = 1e-8,
    from_logits: bool = False,
) -> torch.Tensor:
    """15 类划分的交叉熵 —— **只允许用在第 2 遍(第 ④ 步)**。

    唯一口径 §空缺 1 / §空缺 5:
        "第 ② 步的分区预测只通过这条回路接受梯度,不设直接监督"
        "两遍是否都算分区损失? → 只在第 ④ 步算"
    因此调用方必须传 `aux["class_prob"]`(第 2 遍)。本文件另提供
    `partition_loss_from_aux()` 把这条规定收敛到唯一入口。

    Args:
        class_prob: (B,15,h,w) 的**概率**(GFB 的 softmax 输出)。
                    若 `from_logits=True`,则传 (B,15,h,w) 的 logits。
        gt_class:   (B,h,w) long,`targets.instance_to_window_class` 的输出;
                    不可用窗口为 -100。
        ignore_index: 与 targets 的 IGNORE_INDEX 一致。
        from_logits: True 时走 `F.cross_entropy`(数值更稳)。

    Returns:
        标量张量。**若整张图都没有有效窗口**,返回与输入计算图相连的 0
        (§空缺 5:"无有效窗口的样本 → 该图跳过 GFB 两项损失")。
    """
    if class_prob.dim() != 4:
        raise ValueError("class_prob must be (B,15,h,w), got %r" % (tuple(class_prob.shape),))
    if class_prob.shape[1] != 15:
        raise ValueError("class_prob must have 15 classes, got %d" % class_prob.shape[1])
    expect = (class_prob.shape[0], class_prob.shape[2], class_prob.shape[3])
    if tuple(gt_class.shape) != expect:
        raise ValueError(
            "gt_class shape %r does not match class_prob %r"
            % (tuple(gt_class.shape), expect)
        )
    if gt_class.is_floating_point():
        raise TypeError("gt_class must be integer labels, got %s" % gt_class.dtype)
    gt = gt_class.to(torch.long)

    if int((gt != ignore_index).sum()) == 0:
        # 全图无有效窗口:返回 0,但保持与计算图相连(反传安全)
        return class_prob.sum() * 0.0

    if from_logits:
        return F.cross_entropy(class_prob, gt, ignore_index=ignore_index)
    logp = torch.log(class_prob.clamp_min(eps))
    return F.nll_loss(logp, gt, ignore_index=ignore_index)


def partition_loss_from_aux(
    aux: Dict[str, torch.Tensor],
    gt_class: torch.Tensor,
    ignore_index: int = -100,
    eps: float = 1e-8,
) -> torch.Tensor:
    """从 `GFBHead` 的 `aux` 里取**第 2 遍**的 `class_prob` 算分区 CE。

    这是唯一允许的入口:它只读 `aux["class_prob"]`,
    `aux["class_prob_pass1"]` 即使存在也**永远不会**被读到 ——
    §空缺 1/5 的硬规定落在这里。
    """
    if "class_prob" not in aux:
        raise KeyError("aux is missing 'class_prob' (the pass-2 partition output)")
    return partition_loss(aux["class_prob"], gt_class, ignore_index=ignore_index, eps=eps)


def _complete_partition_terms(class_logits, full_class, beta):
    if (class_logits.ndim != 4 or class_logits.shape[1] != 15
            or full_class.shape != class_logits[:, 0].shape or full_class.dtype != torch.long):
        raise ValueError("expected logits (B,15,h,w) and full_class (B,h,w) long")
    if not 1 <= beta < float("inf"):
        raise ValueError("beta must be finite and at least 1")
    z = class_logits.float()
    full = full_class != -100
    ce = F.cross_entropy(z, full_class, ignore_index=-100, reduction="none")
    full_w = full.to(z.dtype) * torch.where(full_class == 0, 1., beta)
    return z, full, full_w, (full_w * ce).sum()


def weighted_partition_loss(class_logits, full_class, beta=4.0):
    """Reweight only old-valid windows, using FP32 per-window cross entropy."""
    z, full, full_w, total = _complete_partition_terms(class_logits, full_class, beta)
    sumw = full_w.sum()
    return total / sumw.clamp_min(1.), {
        "n_F": full.sum().detach(), "n_D": full.new_zeros((), dtype=torch.long),
        "sumw_F": sumw.detach(), "sumw_D": z.new_zeros(()),
    }


def partial_partition_loss(class_logits, full_class, known, y, allowed, beta=4.0, *, d_coef=0.5):
    """Normalize each group independently before combining its loss."""
    z, full, full_w, total_f = _complete_partition_terms(class_logits, full_class, beta)
    if (known.shape != (z.shape[0], 6, *z.shape[-2:]) or y.shape != known.shape
            or allowed.shape != z.shape or any(t.dtype != torch.bool for t in (known, y, allowed))):
        raise ValueError("expected boolean K4 known/y and 15-class allowed tensors matching the logits")
    if not 0 <= d_coef <= 1:
        raise ValueError("d_coef must lie in [0,1]")
    n_known = known.sum(dim=1)
    extra = ~full & (n_known > 0)
    if torch.any(extra & ~allowed.any(dim=1)):
        raise ValueError("a supervised partial window has no allowed partition")
    # Excluded rows have all classes restored to avoid the undefined gradient
    # of logsumexp over an all-negative-infinity row.
    masked = z.masked_fill(~allowed & extra.unsqueeze(1), -torch.inf)
    ce_d = (torch.logsumexp(z, dim=1) - torch.logsumexp(masked, dim=1)).clamp(max=15.)
    sep, same = extra & ~allowed[:, 0], extra & allowed[:, 0]
    density = n_known.to(z.dtype) / 6.
    w_sep, w_same = density * sep * beta, density * same
    sumw_f, sumw_sep, sumw_same = full_w.sum(), w_sep.sum(), w_same.sum()
    sumw_d = sumw_sep + sumw_same
    loss_f = total_f / sumw_f.clamp_min(1.)
    loss_sep = (w_sep * ce_d).sum() / sumw_sep.clamp_min(1. / 6.)
    loss_same = (w_same * ce_d).sum() / sumw_same.clamp_min(1. / 6.)
    loss_d = torch.where((sumw_sep > 0) & (sumw_same > 0),
                         (beta * loss_sep + loss_same) / (beta + 1.), loss_sep + loss_same)
    both = (sumw_f > 0) & (sumw_d > 0)
    loss = torch.where(both, (loss_f + d_coef * loss_d) / (1. + d_coef), loss_f + loss_d)
    return loss, {"n_F": full.sum().detach(), "n_D": extra.sum().detach(),
                  "n_D_sep": sep.sum().detach(), "n_D_same": same.sum().detach(),
                  "sumw_F": sumw_f.detach(), "sumw_D": sumw_d.detach()}


# ---------------------------------------------------------------- consistency
def _consistency_terms(
    pair_prob: torch.Tensor,
    valid_win: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (Σ_w (p_w - mean_w)^2 的和, 参与比较的项数)。"""
    if pair_prob.dim() != 4:
        raise ValueError("pair_prob must be (B,6,h,w), got %r" % (tuple(pair_prob.shape),))
    if pair_prob.shape[1] != 6:
        raise ValueError("pair_prob must have 6 pairs, got %d" % pair_prob.shape[1])
    b, _, wr, wc = pair_prob.shape
    ref = pair_prob
    dtype = pair_prob.dtype

    dev_sum = ref.sum() * 0.0
    n_terms = torch.zeros((), device=pair_prob.device, dtype=pair_prob.dtype)

    if wr >= 2:
        # 水平相邻格子对 (r,c)-(r,c+1):窗口 (r,c) 的 k=TOP 与窗口 (r-1,c) 的 k=BOT
        a = pair_prob[:, K_HORIZ_TOP, 1:, :]        # (B,wr-1,wc)
        bb = pair_prob[:, K_HORIZ_BOT, :-1, :]
        dev = (a - bb) ** 2 / 2.0                   # 两个窗口时 = (p1-p2)^2 / 2
        if valid_win is not None:
            m = (valid_win[:, 1:, :] & valid_win[:, :-1, :]).to(dtype)
        else:
            m = torch.ones_like(dev)
        dev_sum = dev_sum + (dev * m).sum()
        n_terms = n_terms + m.sum()

    if wc >= 2:
        # 垂直相邻格子对 (r,c)-(r+1,c):窗口 (r,c) 的 k=LEFT 与窗口 (r,c-1) 的 k=RIGHT
        a = pair_prob[:, K_VERT_LEFT, :, 1:]         # (B,wr,wc-1)
        bb = pair_prob[:, K_VERT_RIGHT, :, :-1]
        dev = (a - bb) ** 2 / 2.0
        if valid_win is not None:
            m = (valid_win[:, :, 1:] & valid_win[:, :, :-1]).to(dtype)
        else:
            m = torch.ones_like(dev)
        dev_sum = dev_sum + (dev * m).sum()
        n_terms = n_terms + m.sum()

    return dev_sum, n_terms


def consistency_loss(
    pair_prob_pass1: Optional[torch.Tensor],
    pair_prob: Optional[torch.Tensor] = None,
    *,
    valid_win: Optional[torch.Tensor] = None,
    include_pass1: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    """重叠窗口一致性项(唯一口径 §空缺 6)。

    **定义(逐字)**:对每一对相邻格子 (i,j),收集所有覆盖它们的窗口;每个窗口 w
    给出 p_w = P_w(i,j 同组);惩罚 Var_w(p_w),等价地 Σ_w (p_w - mean_w)^2。

    **比较关系,不比较组编号**:15 类的类号是**窗口内的局部编号**,跨窗口没有可比
    性;但"这两个格子同不同组"与编号无关,所以可以跨窗口比较。本函数的每一项都是
    两个 p_w 之差,**没有用到任何 class 下标**。

    几何(由 ALL_PAIRS / WINDOW_OFFSETS 推出,import 时断言):
      * 水平相邻格子对 (r,c)-(r,c+1):被窗口 (r,c) 与窗口 (r-1,c) 同时覆盖 —— 冗余 2;
      * 垂直相邻格子对 (r,c)-(r+1,c):被窗口 (r,c) 与窗口 (r,c-1) 同时覆盖 —— 冗余 2;
      * **对角相邻格子对只出现在 1 个窗口里(冗余度 1)⇒ 本约束对它恒等于 0,
        不产生任何梯度。** 这是 §空缺 6 要求写进 Limitations 的第一条
        (实测:相邻对冗余 2、对角对冗余 1,见 §四)。
      两个窗口时 Σ_w (p_w - mean_w)^2 = (p_1 - p_2)^2 / 2,本函数用的就是这个形式。

    **归约口径(reduction)**:每个(格子对, 样本)算**一个** term —— 即先对覆盖该
    格子对的窗口求和,再对所有 term 取平均。所以两个窗口时的 term 就是
    (p1-p2)^2/2;若换成"对每个窗口值取平均"会差一个 2 倍,调 loss 权重时要按这个
    口径记录。

    签名(重要):
        参考调用点写的是 `consistency_loss(pair_prob_pass1, pair_prob)`。但唯一口径
        把一致性定义在**同一张预测图的不同窗口之间**,不是"两遍之间"。因此:
          * 默认 `include_pass1=False`:只对**第 2 遍**的 `pair_prob` 计算。
            这也是纪律要求 —— §空缺 1/5 规定第 1 遍不设直接监督、只能通过回路取
            梯度,对 pass1 加一致性惩罚等于绕过这条规定。
          * `include_pass1=True` 仅供消融:pass1 与 pass2 各自的跨窗口项取平均。
          * 只传一个位置参数时(如 feedback=False 的 A1/A2,没有 pass1),
            它就是被使用的那张图。

    Args:
        pair_prob_pass1: 第 1 遍的 (B,6,h,w);feedback=False 时可传 None。
        pair_prob:       第 2 遍的 (B,6,h,w);为 None 时退用 pass1。
        valid_win: 可选 (B,h,w) bool,来自 `targets.instance_to_window_class()[1]`。
                   **强烈建议传**:不传时背景/混合窗口的乱预测也会被惩罚,纯属噪声。
        include_pass1: 见上,默认 False。
        reduction: "mean" | "sum"。

    Returns:
        标量张量;没有可比较的窗口对时返回与计算图相连的 0。
    """
    maps = []
    if include_pass1 and pair_prob_pass1 is not None:
        maps.append(pair_prob_pass1)
    final = pair_prob if pair_prob is not None else pair_prob_pass1
    if final is None:
        raise ValueError("consistency_loss needs at least one of pair_prob / pair_prob_pass1")
    maps.append(final)

    if valid_win is not None:
        wr, wc = final.shape[2], final.shape[3]
        if tuple(valid_win.shape) != (final.shape[0], wr, wc):
            raise ValueError(
                "valid_win shape %r does not match pair_prob %r"
                % (tuple(valid_win.shape), (final.shape[0], wr, wc))
            )

    total = None
    count = None
    for m in maps:
        dev, n = _consistency_terms(m, valid_win)
        total = dev if total is None else total + dev
        count = n if count is None else count + n

    if reduction == "sum":
        return total
    if reduction == "mean":
        if float(count) == 0.0:
            return total * 0.0
        return total / count
    raise ValueError("reduction must be 'mean' or 'sum', got %r" % (reduction,))
