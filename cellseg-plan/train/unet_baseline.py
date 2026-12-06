"""U-Net baseline for the same split / same watershed / same evaluator.

This is the "ordinary segmentation model" reference: a plain 4-level U-Net
trained with the same semantic loss and the same data pipeline as our model, so
that the corrected-vs-pinned comparison has a non-SAM baseline. It produces
probability maps in the same `<tile_id>.npz` format as infer.py, so evaluate.py
can score it unchanged.

    python unet_baseline.py --manifest ... --split-train train --out work/run_UNet
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "audit"))

from cellseg_data import CellBinDBDataset, load_image, resize_image  # noqa: E402
from losses import semantic_loss                                     # noqa: E402


def conv_block(cin: int, cout: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32) -> None:
        super().__init__()
        self.e1 = conv_block(in_ch, base)
        self.e2 = conv_block(base, base * 2)
        self.e3 = conv_block(base * 2, base * 4)
        self.e4 = conv_block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = conv_block(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = conv_block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = conv_block(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        # logits at input resolution
        return F.interpolate(self.head(d1), size=x.shape[-2:], mode="bilinear", align_corners=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1024)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    tr = CellBinDBDataset(args.manifest, "train", args.size, train_mode=True)
    va = CellBinDBDataset(args.manifest, "val", args.size, train_mode=False)
    dl_tr = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                       pin_memory=True, drop_last=True)
    dl_va = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                       pin_memory=True)

    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    total = args.epochs * max(len(dl_tr), 1)
    warm = min(100, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    best = float("inf")

    for ep in range(1, args.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for b in dl_tr:
            x = b["image"].to(device, non_blocking=True)
            inst = b["inst"].to(device, non_blocking=True)
            y = (inst > 0).float().unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = semantic_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += float(loss.detach()); n += 1
        model.eval()
        vl, nv = 0.0, 0
        with torch.no_grad():
            for b in dl_va:
                x = b["image"].to(device)
                y = (b["inst"].to(device) > 0).float().unsqueeze(1)
                vl += float(semantic_loss(model(x).float(), y)); nv += 1
        vl /= max(nv, 1)
        print("epoch %d/%d train %.4f val %.4f" % (ep, args.epochs, tl / max(n, 1), vl), flush=True)
        torch.save({"model": model.state_dict()}, os.path.join(args.out, "last.pth"))
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict()}, os.path.join(args.out, "best.pth"))

    # ---- predictions in the shared npz format -----------------------------
    ck = torch.load(os.path.join(args.out, "best.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    with open(args.manifest, "r", encoding="utf-8") as f:
        entries = json.load(f)
    for split in ("test", "val"):
        outd = os.path.join(os.path.dirname(args.out.rstrip("/")), "pred_UNet_%s" % split)
        os.makedirs(outd, exist_ok=True)
        for e in [x for x in entries if x.get("split") == split]:
            img = load_image(e["img"])
            h, w = img.shape[:2]
            xin = resize_image(img, args.size)
            xin = (xin - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            x = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1)))[None].to(device)
            with torch.no_grad():
                p = torch.sigmoid(model(x).float())[0, 0]
                p = F.interpolate(p[None, None], size=(h, w), mode="bilinear",
                                  align_corners=False)[0, 0]
            np.savez_compressed(os.path.join(outd, e["tile_id"].replace("/", "__") + ".npz"),
                                sem=p.half().cpu().numpy())
        print("wrote", outd)


if __name__ == "__main__":
    main()
