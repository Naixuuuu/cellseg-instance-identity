"""GFB 侧挂支路:把 audit/gfb_module.py 的 GFB 接到 up3(64 @ 1/4)上。

唯一口径(架构说明-A2与GFB回路-唯一口径.md)对这里的硬约束
------------------------------------------------------------
* §一 / §三:"up3 (64 @ 1/4) 分出两条**并行**的路 —— 语义头 与 GFB 侧挂支路。
  **GFB 不插在 up3 和语义头之间。**" 本文件只负责侧挂那一条,绝不改语义头输入。
* §空缺 3:"GFB 输出 → 边界头 = 传**重平均后的特征图**,不传窗口级概率;
  边界头 = 1×1 卷积 : M(64 @ 1/4) → C_b @ 1/4,**C_b = 1**"。
  所以本文件的 `boundary_head` 只读 `gfb(feat)["feat_out"]`(即 M),
  不读 class_prob / pair_prob,输出 (B,1,H/4,W/4) 与输入同分辨率。
* §空缺 5:"分区损失**只在第 ④ 步**(第 2 遍)算,第 ② 步不设直接监督"。
  本文件把两遍的概率**都**放进 aux,但损失端(losses.partition_loss)只许取
  第 2 遍的 `class_prob`;第 1 遍的 key 只为一致性/诊断保留。
* mode / feedback 两个开关对应 A0/A1/A2/A4/A5/A6 消融:
    mode="edge"      + feedback=False -> A0/A1(逐对)
    mode="partition" + feedback=False -> A2(联合分区,无回路)
    mode="edge"      + feedback=True  -> A4(回路,无联合分区)
    mode="partition" + feedback=True  -> A5/A6(主方法)

上游状态(2026-11-07)
--------------------
`audit/gfb_module.py` 早前有 3 处实现缺陷(scorer 输入布局、ctx 的 avg_pool 形状、
regroup 的 einsum 下标),已在源头修好;本文件**不含**任何兼容层或补丁,
直接 `from gfb_module import GFB`。回归测试见
`test_model.py::test_upstream_gfb_regression`。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

# ---------------------------------------------------------------- audit import
_AUDIT_DIR = Path(__file__).resolve().parent.parent / "audit"
if str(_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(_AUDIT_DIR))

try:
    from gfb_module import N_CLASSES, GFB  # noqa: E402
except ImportError as exc:  # pragma: no cover - only on a broken checkout
    raise ImportError(
        "cannot import gfb_module from %s (expected audit/gfb_module.py)" % _AUDIT_DIR
    ) from exc

__all__ = ["N_CLASSES", "GFBHead"]


class GFBHead(nn.Module):
    """up3(64 @ 1/4)之后的 GFB 侧挂支路 + 边界头。

    结构(唯一口径 §一 的 ★侧挂支路):

        up3 feature (B,64,H/4,W/4)
              │
              ├─► GFB(in_ch=64, hidden=hidden, mode=..., feedback=...)
              │        ├─ feat_out   : 重平均后的特征 M (B,64,H/4,W/4)
              │        └─ class_prob / pair_prob (+ *_pass1,feedback 时)
              │
              └─► (并行,不在本模块内)语义头

        M ─► 1×1 conv ─► boundary_logits (B,1,H/4,W/4)     §空缺 3,C_b = 1

    Args:
        in_ch:     输入通道,必须 = up3 的输出通道(上游 `Up(128,64)` => 64)
        hidden:    GFB 打分网络的宽度
        mode:      "partition" | "edge",见模块 docstring 的消融映射
        feedback:  False = 只预测一遍(A1/A2);True = 重平均后再预测(A4/A5/A6)
        ctx:       GFB 打分用的上下文半径(0 = 只看窗口)
        boundary:  False = 不建边界头(只测语义/分区的消融)
        boundary_ch: C_b,唯一口径定为 1(多通道含义未定义,故禁止 != 1)

    Returns (forward):
        dict with
          "boundary_logits": (B,1,H/4,W/4) or None (`boundary=False`)
          "aux": {"class_prob", "pair_prob"} + {"class_prob_pass1", "pair_prob_pass1"}
                 (pass1 的两个 key **只在 feedback=True 时存在**)
          "feat_out": (B,in_ch,H/4,W/4) 重平均后的特征 M(边界头/下游读它)

    形状约定:窗口是 2×2 格子,所以窗口级输出比输入特征图**各少 1**:
        feat (B,C,H,W) -> class_prob (B,15,H-1,W-1), pair_prob (B,6,H-1,W-1)
    而 boundary_logits 与 feat_out 保持 (B,1,H,W) / (B,C,H,W)。
    """

    def __init__(
        self,
        in_ch: int = 64,
        hidden: int = 64,
        mode: str = "partition",
        feedback: bool = True,
        ctx: int = 1,
        boundary: bool = True,
        boundary_ch: int = 1,
    ) -> None:
        super().__init__()
        if in_ch <= 0:
            raise ValueError("in_ch must be positive, got %r" % (in_ch,))
        if mode not in ("edge", "partition"):
            raise ValueError("mode must be 'edge' or 'partition', got %r" % (mode,))
        if boundary_ch != 1:
            raise ValueError(
                "C_b must be 1: 唯一口径 §空缺 3 明确写 '多通道含义无法定义'; "
                "got boundary_ch=%r" % (boundary_ch,)
            )
        self.in_ch = int(in_ch)
        self.hidden = int(hidden)
        self.mode = mode
        self.feedback = bool(feedback)
        self.ctx = int(ctx)
        self.boundary_ch = int(boundary_ch)

        self.return_class_logits = False
        self.gfb = GFB(
            in_ch=in_ch,
            hidden=hidden,
            mode=mode,
            feedback=feedback,
            ctx=ctx,
        )
        # 边界头:1×1 卷积作用在**重平均后的特征图**上(§空缺 3)
        self.boundary_head = nn.Conv2d(in_ch, boundary_ch, kernel_size=1) if boundary else None

    # -- helpers -------------------------------------------------------------
    @property
    def n_classes(self) -> int:
        return N_CLASSES

    def extra_repr(self) -> str:
        return (
            "in_ch=%d, mode=%r, feedback=%r, ctx=%d, boundary=%s"
            % (self.in_ch, self.mode, self.feedback, self.ctx,
               self.boundary_head is not None)
        )

    # -- forward -------------------------------------------------------------
    def forward(self, feat: torch.Tensor) -> Dict[str, object]:
        if feat.dim() != 4:
            raise ValueError("GFBHead expects (B,C,H,W), got shape %r" % (tuple(feat.shape),))
        if feat.shape[1] != self.in_ch:
            raise ValueError(
                "GFBHead(in_ch=%d) got %d channels; up3 must feed 64 @ 1/4"
                % (self.in_ch, feat.shape[1])
            )

        want_logits = self.training and self.return_class_logits and self.mode == "partition"
        out = self.gfb(feat, return_class_logits=True) if want_logits else self.gfb(feat)

        aux: Dict[str, torch.Tensor] = {
            "class_prob": out["class_prob"],
            "pair_prob": out["pair_prob"],
        }
        if want_logits:
            aux["class_logits"] = out["class_logits"]
        if "class_prob_pass1" in out:
            aux["class_prob_pass1"] = out["class_prob_pass1"]
            aux["pair_prob_pass1"] = out["pair_prob_pass1"]

        boundary_logits: Optional[torch.Tensor]
        if self.boundary_head is not None:
            # 只读 feat_out(M),不读窗口级概率 —— §空缺 3
            boundary_logits = self.boundary_head(out["feat_out"])
        else:
            boundary_logits = None

        return {
            "boundary_logits": boundary_logits,
            "aux": aux,
            "feat_out": out["feat_out"],
        }
