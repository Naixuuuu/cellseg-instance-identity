"""Real-tensor shape/alignment check for the GFB branch (the risk the model
agent flagged: aux["class_prob"] is (H/4-1) while GT windows are (H//4-1)).

Runs at 352 and 256, partition and edge modes, and reports every loss so the
magnitudes can be sanity-checked before a long run.

    cd /home/waas/cellseg/code/cellseg
    /root/miniconda3/envs/cellseg/bin/python /home/waas/cellseg/cloud/check_shapes.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/home/waas/cellseg/code/cellseg/train")
sys.path.insert(0, "/home/waas/cellseg/code/cellseg/audit")

import losses as L          # noqa: E402
import targets              # noqa: E402
from wrap_model import build_model  # noqa: E402

CKPT = "/root/cellseg/ckpt/sam2_hiera_large.pt"


def fake_instances(h: int, w: int, n: int = 24) -> torch.Tensor:
    """Tile the image into n blobs with distinct ids (no edge sharing)."""
    inst = torch.zeros(1, h, w, dtype=torch.long)
    side = int(n ** 0.5)
    ch, cw = h // side, w // side
    lab = 2
    for i in range(side):
        for j in range(side):
            inst[0, i * ch + 2: (i + 1) * ch - 2, j * cw + 2: (j + 1) * cw - 2] = lab
            lab += 1
    return inst


def main() -> None:
    for size in (352, 256):
        for mode, fb in (("partition", True), ("edge", False)):
            model = build_model({"hiera_ckpt": CKPT, "mode": mode, "feedback": fb,
                                 "boundary": True, "finetune_encoder": False}).cuda().eval()
            x = torch.randn(2, 3, size, size, device="cuda")
            inst = fake_instances(size, size)
            inst = torch.cat([inst, inst], dim=0).cuda()
            with torch.no_grad():
                sem, o1, o2, bnd, aux = model(x)
                gt_cls, valid = targets.instance_to_window_class(inst, stride=4)
                bnd_t = targets.instance_to_boundary(inst, stride=4)
                sem_t = (inst > 0).float().unsqueeze(1)
                ls = L.semantic_loss(sem.float(), sem_t)
                lb = L.boundary_loss(bnd.float(), bnd_t, pos_weight=25.0)
                if mode == "partition":
                    lp = L.partition_loss_from_aux(aux, gt_cls)
                else:
                    from gfb_module import PARTITIONS, ALL_PAIRS
                    ps = torch.tensor([[1.0 if p[i] == p[j] else 0.0 for (i, j) in ALL_PAIRS]
                                       for p in PARTITIONS], device="cuda")
                    pt = ps[gt_cls.clamp_min(0)].permute(0, 3, 1, 2)
                    m = valid.unsqueeze(1).expand_as(pt)
                    bce = torch.nn.functional.binary_cross_entropy(
                        aux["pair_prob"].float().clamp(1e-6, 1 - 1e-6), pt, reduction="none")
                    lp = (bce * m).sum() / m.sum().clamp_min(1)
                msg = ("size=%d mode=%-9s sem=%s cls=%s bnd=%s | gt_cls=%s valid=%.3f | "
                       "losses sem=%.3f bnd=%.3f part=%.3f"
                       % (size, mode, tuple(aux["class_prob"].shape[-2:]) if "class_prob" in aux else "-",
                          tuple(aux["class_prob"].shape[-2:]) if "class_prob" in aux else "-",
                          tuple(bnd.shape[-2:]), tuple(gt_cls.shape[-2:]),
                          float(valid.float().mean()), float(ls), float(lb), float(lp)))
                print(msg)
                if mode == "partition":
                    assert aux["class_prob"].shape[-2:] == gt_cls.shape[-2:], "window mismatch"

                if fb:
                    lc = L.consistency_loss(aux["pair_prob_pass1"].float(),
                                            aux["pair_prob"].float(), valid_win=valid)
                    print("   consistency = %.3e" % float(lc))
    print("OK")


if __name__ == "__main__":
    main()
