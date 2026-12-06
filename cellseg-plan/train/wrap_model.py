"""把 GFB 侧挂支路接到上游 SAM2-UNet 上:全模型的前向接线 + 冻结策略 + 构建入口。

接线(唯一口径 §一 / §三)
--------------------------
上游 `vendor/SAM2-UNet-main/SAM2UNet.py` 的 forward 是:

    x1..x4 = encoder(x) -> rfb1..4
    x = up1(x4, x3)   ; out1 = side1(x) x16
    x = up2(x, x2)    ; out2 = side2(x) x8
    x = up3(x, x1)    ; out  = head(x)  x4      <- 这里的 x 就是 64 通道 @1/4 的最细特征
    return out, out1, out2

上游把 `up3` 的输出**直接**喂给 `head`,中间没有变量可截。所以本包装器必须照抄这
7 行(而不是调用 `backbone.forward`),在那两行之间插一个 tap:

    x = up3(x, x1)                # 64 @ 1/4
        ├─► GFBHead(x)            # ★侧挂支路:GFB -> 边界头,只读 x
        └─► head(x) -> x4 上采样   # 主路径,输入仍然是 x,**没有**被 GFB 改过

**GFB 与语义头是并行的两条路,都从 up3 出发;GFB 不插在 up3 与语义头之间。**
(`out1`, `out2` 是上游自带的深监督侧输出,保持原样。)

注意:上游 `F.interpolate(..., mode='bilinear')` 没写 `align_corners`,PyTorch 会
按默认 False 处理并打 warning。本文件显式写 `align_corners=False`,数值与上游一致。

编码器冻结策略(论文贡献之一:全量微调)
----------------------------------------
上游 `SAM2UNet.__init__` 里先 `for p in self.encoder.parameters(): p.requires_grad=False`,
**然后**才把每个 block 包进 `Adapter(block)`(Adapter 里新加的 `prompt_learn` 默认可训)。
所以"上游默认"= Hiera trunk 冻结、Adapter / RFB / 解码器 / 头可训。

`freeze_encoder(True)` 复现这个默认:`encoder` 下除 `*.prompt_learn.*` 以外的参数全部
`requires_grad=False`;`freeze_encoder(False)` = 全量微调,`encoder` 下全部可训。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfb_side import GFBHead

__all__ = [
    "SAM2UNetGFB",
    "build_model",
    "build_sam2unet",
    "load_vendor_sam2unet",
    "count_parameters",
]

# 1/4 特征图的通道数:上游 `Up(128, 64)` 的输出
UP3_CHANNELS = 64


# ---------------------------------------------------------------- vendor import
def _default_vendor_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "vendor" / "SAM2-UNet-main"


def load_vendor_sam2unet(vendor_dir: Optional[str] = None):
    """从 vendored 的 SAM2-UNet 里取出 `SAM2UNet` 类(可配置路径)。

    默认路径:`cellseg-plan/vendor/SAM2-UNet-main/SAM2UNet.py`。
    该文件 `from sam2.build_sam import build_sam2`,所以运行环境还需要
    `sam2` 包(就在同一个 vendor 目录下)以及它自己的依赖(hydra 等)。
    """
    vd = Path(vendor_dir) if vendor_dir else _default_vendor_dir()
    entry = vd / "SAM2UNet.py"
    if not entry.is_file():
        raise FileNotFoundError(
            "vendor SAM2UNet not found at %s (pass vendor_dir=...)" % entry
        )
    if str(vd) not in sys.path:
        sys.path.insert(0, str(vd))
    from SAM2UNet import SAM2UNet  # noqa: E402  (path set above)

    return SAM2UNet


def build_sam2unet(hiera_ckpt: Optional[str] = None, vendor_dir: Optional[str] = None):
    """构造上游 SAM2-UNet(Hiera-L 骨干 + RFB + 解码器 + 三个 1×1 头)。"""
    try:
        cls = load_vendor_sam2unet(vendor_dir)
    except Exception as exc:  # noqa: BLE001 - add actionable context
        raise RuntimeError(
            "failed to import the vendor SAM2UNet from %s. It needs the vendored "
            "`sam2` package plus its dependencies (hydra-core, iopath, ...) and the "
            "`sam2_hiera_l.yaml` config. Original error: %s: %s"
            % (vendor_dir or _default_vendor_dir(), type(exc).__name__, exc)
        ) from exc
    return cls(checkpoint_path=hiera_ckpt)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(
        p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only)
    )


# ---------------------------------------------------------------- wrapper
class SAM2UNetGFB(nn.Module):
    """SAM2-UNet + up3 之后的 GFB 侧挂支路。

    Args:
        backbone: 已构造好的上游 `SAM2UNet` 实例;为 None 时用 `hiera_ckpt` /
                  `vendor_dir` 现场构造。测试可以塞一个同接口的假骨干。
        hiera_ckpt: Hiera 权重路径(`sam2_hiera_large.pt`),None = 不加载。
        mode / feedback / hidden / ctx / boundary / in_ch: 透传给 `GFBHead`。
        finetune_encoder: True = 全量微调 Hiera;False = 上游默认(只训 adapter 等)。
        vendor_dir: 见 `load_vendor_sam2unet`。

    Forward:
        (x) -> (sem_logits, out1, out2, boundary_logits, aux)
          sem_logits      (B,1,H,W)      语义头 logits,全分辨率
          out1            (B,1,H,W)      上游深监督侧输出(1/16 上采样)
          out2            (B,1,H,W)      上游深监督侧输出(1/8 上采样)
          boundary_logits (B,1,H/4,W/4)  或 None(`boundary=False`)
          aux             dict,见 `GFBHead`
    """

    def __init__(
        self,
        backbone: Optional[nn.Module] = None,
        *,
        hiera_ckpt: Optional[str] = None,
        mode: str = "partition",
        feedback: bool = True,
        hidden: int = 64,
        ctx: int = 1,
        boundary: bool = True,
        in_ch: int = UP3_CHANNELS,
        finetune_encoder: bool = False,
        vendor_dir: Optional[str] = None,
        detach_side: bool = False,
        fine_bnd: bool = False,
        seed_head: bool = False,
        arch: str = "baseline",
    ) -> None:
        super().__init__()
        if backbone is None:
            backbone = build_sam2unet(hiera_ckpt, vendor_dir)
        self.backbone = backbone
        self.gfb_head = GFBHead(
            in_ch=in_ch,
            hidden=hidden,
            mode=mode,
            feedback=feedback,
            ctx=ctx,
            boundary=boundary,
        )
        self.in_ch = int(in_ch)
        self.finetune_encoder = bool(finetune_encoder)
        # detach_side=True: the side branch reads feat.detach(), so its losses
        # cannot push gradients into the shared trunk. Diagnostic switch: it
        # isolates "auxiliary losses corrupt the main features" from "the module
        # itself has no effect".
        self.detach_side = bool(detach_side)
        # fine_bnd=True: the boundary head runs at 1/2 resolution instead of 1/4.
        # At 1/4 a ~10 px cell spans only ~2.5 feature cells, so boundaries between
        # touching cells are not representable; this is the direct fix for the
        # dominant error (under-separation, n_pred ~ half of n_gt).
        self.seed_head = bool(seed_head)
        if self.seed_head:
            # learned seed/centre heatmap at 1/4: directly targets the dominant
            # error (under-segmentation, n_pred ~ 0.66 of n_gt even after FT).
            self.ctr_head = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1))
        self.fine_bnd = bool(fine_bnd)
        if self.fine_bnd:
            self.bnd_head = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1))
        # 上游构造时已冻结 trunk;这里显式落一次,保证开关语义与 cfg 一致
        self.freeze_encoder(not self.finetune_encoder)
        self.arch = arch
        self.haar = None
        if arch == "haar":
            if (mode != "partition" or feedback or not boundary or detach_side
                    or fine_bnd or seed_head or in_ch != UP3_CHANNELS):
                raise ValueError("arch=haar requires the standard A2 side head (partition, single pass, boundary, 64 channels)")
            from haar import HaarBypass
            # Do not perturb the baseline RNG used for shuffle, worker seeds, or
            # stochastic depth: shared modules are already initialized identically.
            with torch.random.fork_rng(devices=[]):
                self.haar = HaarBypass()
        elif arch != "baseline":
            raise ValueError("unknown arch: %r" % arch)

    # -- freeze / unfreeze ---------------------------------------------------
    def freeze_encoder(self, freeze: bool = True) -> int:
        """冻结 / 解冻 Hiera 编码器。

        `freeze=True`(上游默认):`encoder` 下除 `*.prompt_learn.*`(Adapter 新增的
        两支 MLP)以外的参数全部 `requires_grad=False`;**保留 Adapter 可训**。
        `freeze=False`(全量微调,论文贡献之一):`encoder` 下全部可训。

        Returns:
            编码器里可训参数个数(便于日志核对)。
        """
        encoder = getattr(self.backbone, "encoder", None)
        if encoder is None:
            raise AttributeError(
                "backbone has no `.encoder`; cannot apply the Hiera freeze policy"
            )
        n_trainable = 0
        for name, p in encoder.named_parameters():
            trainable = (not freeze) or ("prompt_learn" in name)
            p.requires_grad_(trainable)
            if trainable:
                n_trainable += p.numel()
        if freeze and n_trainable == 0:
            raise RuntimeError(
                "freeze_encoder(True) left no trainable encoder parameters -- the "
                "upstream Adapter appears to have been renamed (expected names "
                "containing 'prompt_learn'). Refusing to silently train a frozen model."
            )
        self.finetune_encoder = not freeze
        return n_trainable

    # -- forward -------------------------------------------------------------
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict]:
        bb = self.backbone

        # --- 与上游 forward 逐行一致,直到 up3 ---
        x1, x2, x3, x4 = bb.encoder(x)
        x1, x2, x3, x4 = bb.rfb1(x1), bb.rfb2(x2), bb.rfb3(x3), bb.rfb4(x4)

        if self.haar is not None:
            ll2, z2, t4, t8 = self.haar.encode(x)
            x4 = self.haar.context(x4, ll2)
        x = bb.up1(x4, x3)
        if self.haar is not None:
            x = self.haar.msc1(x, t8)
        out1 = F.interpolate(bb.side1(x), scale_factor=16, mode="bilinear",
                             align_corners=False)
        x = bb.up2(x, x2)
        if self.haar is not None:
            x = self.haar.msc2(x, t4)
        out2 = F.interpolate(bb.side2(x), scale_factor=8, mode="bilinear",
                             align_corners=False)
        feat = bb.up3(x, x1)          # (B,64,H/4,W/4)
        if self.haar is not None:
            feat = self.haar.inject4(feat, t4)  # F' is shared, not fed back by GFB

        if feat.shape[1] != self.in_ch:
            raise RuntimeError(
                "up3 produced %d channels but GFBHead expects %d; the decoder wiring "
                "of the backbone does not match UP3_CHANNELS"
                % (feat.shape[1], self.in_ch)
            )

        # --- ★ 侧挂支路(GFB + 边界头),与语义头并行 ---
        side_in = feat.detach() if self.detach_side else feat
        head_out = self.gfb_head(side_in)

        # Both heads read F (baseline) or F' (Haar); GFB never writes back.
        quarter_logits = bb.head(feat)
        sem_logits = F.interpolate(quarter_logits, scale_factor=4, mode="bilinear",
                                   align_corners=False)
        if self.haar is not None:
            sem_logits = sem_logits + self.haar.logit_residual(quarter_logits, z2)

        if self.fine_bnd:
            up = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)
            bnd_out = self.bnd_head(up)
        else:
            bnd_out = head_out["boundary_logits"]

        if self.seed_head:
            head_out["aux"]["center"] = self.ctr_head(side_in)

        return sem_logits, out1, out2, bnd_out, head_out["aux"]

    # -- misc ----------------------------------------------------------------
    def extra_repr(self) -> str:
        return "finetune_encoder=%r, in_ch=%d" % (self.finetune_encoder, self.in_ch)


# ---------------------------------------------------------------- build entry
_ALLOWED_CFG_KEYS = {
    "hiera_ckpt",
    "mode",
    "feedback",
    "boundary",
    "finetune_encoder",
    # 可选(默认值即可跑)
    "hidden",
    "ctx",
    "in_ch",
    "vendor_dir",
    "arch",
    "detach_side",
    "fine_bnd",
    "seed_head",
}


def build_model(cfg: Dict) -> SAM2UNetGFB:
    """按 dict 配置构造模型(训练脚本的唯一模型入口)。

    必填键(可以缺省,用默认值;但**写错的键会报错**,避免静默):
        hiera_ckpt:       str | None,Hiera 权重路径
        mode:             "partition" | "edge"      默认 "partition"
        feedback:         bool                      默认 True
        boundary:         bool                      默认 True
        finetune_encoder: bool                      默认 False(上游默认冻结)

    可选键: hidden(64)、ctx(1)、in_ch(64)、vendor_dir(None)。

    Example:
        >>> model = build_model({              # doctest: +SKIP
        ...     "hiera_ckpt": "/data/sam2_hiera_large.pt",
        ...     "mode": "partition",
        ...     "feedback": True,
        ...     "boundary": True,
        ...     "finetune_encoder": True,
        ... })
    """
    if not isinstance(cfg, dict):
        raise TypeError("build_model expects a dict, got %r" % (type(cfg).__name__,))
    unknown = set(cfg) - _ALLOWED_CFG_KEYS
    if unknown:
        raise ValueError(
            "unknown cfg key(s) %r; allowed keys: %r"
            % (sorted(unknown), sorted(_ALLOWED_CFG_KEYS))
        )
    mode = cfg.get("mode", "partition")
    if mode not in ("edge", "partition"):
        raise ValueError("cfg['mode'] must be 'partition' or 'edge', got %r" % (mode,))

    arch = cfg.get("arch", "baseline")
    return SAM2UNetGFB(
        backbone=None,
        hiera_ckpt=cfg.get("hiera_ckpt"),
        arch=arch,
        mode=mode,
        feedback=bool(cfg.get("feedback", arch != "haar")),
        hidden=int(cfg.get("hidden", 64)),
        ctx=int(cfg.get("ctx", 1)),
        boundary=bool(cfg.get("boundary", True)),
        in_ch=int(cfg.get("in_ch", UP3_CHANNELS)),
        finetune_encoder=bool(cfg.get("finetune_encoder", arch == "haar")),
        vendor_dir=cfg.get("vendor_dir"),
        detach_side=bool(cfg.get("detach_side", False)),
        fine_bnd=bool(cfg.get("fine_bnd", False)),
        seed_head=bool(cfg.get("seed_head", False)),
    )
