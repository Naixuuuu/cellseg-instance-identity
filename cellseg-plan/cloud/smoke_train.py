"""Smoke-test train.py's real epoch loop with synthetic batches.

Validates the exact code path (model -> losses -> backward -> optimizer) on the
GPU without depending on the dataset module. Two batches suffice: what must hold
is that every loss is finite, gradients flow, and a step changes a weight.

    cd /home/waas/cellseg/code/cellseg/train
    /root/miniconda3/envs/cellseg/bin/python /home/waas/cellseg/cloud/smoke_train.py A5
"""
import sys

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/home/waas/cellseg/code/cellseg/train")
sys.path.insert(0, "/home/waas/cellseg/code/cellseg/audit")

import train as T  # noqa: E402
from wrap_model import build_model  # noqa: E402

CKPT = "/root/cellseg/ckpt/sam2_hiera_large.pt"


class Synthetic(Dataset):
    """4 tiles of 256x256 with well-separated blobs (no edge sharing)."""

    def __init__(self, n=4, size=256):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = self.size
        img = torch.rand(3, s, s)
        inst = torch.zeros(s, s, dtype=torch.long)
        lab = 2
        for a in range(4):
            for b in range(4):
                inst[a * 60 + 10: a * 60 + 55, b * 60 + 10: b * 60 + 55] = lab
                lab += 1
        return {"image": img, "inst": inst, "tile_id": "syn-%d" % i}


def main() -> None:
    cfg_name = sys.argv[1] if len(sys.argv) > 1 else "A5"
    cfg = dict(T.CFG[cfg_name])
    model = build_model({"hiera_ckpt": CKPT, "mode": cfg["mode"],
                         "feedback": cfg["feedback"], "boundary": cfg["boundary"],
                         "finetune_encoder": False}).cuda()
    dl = DataLoader(Synthetic(), batch_size=2, shuffle=False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    before = next(p.detach().clone() for p in model.parameters() if p.requires_grad)
    tr, parts = T.epoch_pass(model, dl, torch.device("cuda"), opt, scaler, cfg, True, limit=2)
    va, _ = T.epoch_pass(model, dl, torch.device("cuda"), None, scaler, cfg, False, limit=1)
    after = next(p.detach().clone() for p in model.parameters() if p.requires_grad)
    moved = float((after - before).abs().max())
    print("cfg=%s train_loss=%.4f val_loss=%.4f parts=%s weight_delta=%.3e"
          % (cfg_name, tr, va, {k: round(v, 4) for k, v in parts.items()}, moved))
    assert torch.isfinite(torch.tensor(tr)) and tr > 0, "non-finite train loss"
    assert moved > 0, "optimizer step did not change any trainable weight"
    print("OK")


if __name__ == "__main__":
    main()
