"""Smoke test: build SAM2-UNet with the SAM2 Hiera-L checkpoint and run one forward.

Run on the GPU box from the repo root:
    cd /home/waas/cellseg/code/SAM2-UNet-main
    /root/miniconda3/envs/cellseg/bin/python /home/waas/cellseg/cloud/smoke_model.py \
        /home/waas/cellseg/ckpt/sam2_hiera_large.pt
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())

from SAM2UNet import SAM2UNet


def main() -> None:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    t0 = time.time()
    model = SAM2UNet(ckpt).cuda().eval()
    print("build: %.1fs (ckpt=%s)" % (time.time() - t0, ckpt))

    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("params: total %.1fM, trainable %.1fM" % (n_all / 1e6, n_train / 1e6))

    for bs, size in ((1, 352), (2, 256)):
        x = torch.randn(bs, 3, size, size).cuda()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.no_grad():
            out, o1, o2 = model(x)
        torch.cuda.synchronize()
        print("fwd bs=%d size=%d: %.0f ms, out %s, peak %.2f GB"
              % (bs, size, (time.time() - t) * 1000, tuple(out.shape),
                 torch.cuda.max_memory_allocated() / 1e9))

    # one backward step to confirm gradients reach the adapter + decoder
    model.train()
    x = torch.randn(1, 3, 352, 352).cuda()
    out, o1, o2 = model(x)
    loss = out.mean() + o1.mean() + o2.mean()
    loss.backward()
    g_adapter = sum(p.grad.abs().sum().item() for p in model.encoder.blocks[0].parameters()
                    if p.grad is not None)
    g_head = model.head.weight.grad.abs().sum().item()
    print("grad: adapter-block0 %.3e, head %.3e" % (g_adapter, g_head))
    print("OK")


if __name__ == "__main__":
    main()
