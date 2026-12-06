"""End-to-end smoke test on ONE real CellBinDB tile.

Chain exercised: tif -> input adaptation -> SAM2-UNet (pretrained Hiera, untrained
heads) -> semantic probability -> fixed-parameter watershed -> both evaluation paths.

This is a plumbing test, not a result: the heads are untrained, so PQ is expected
to be poor. What must hold is that every stage runs, shapes agree, and the two
evaluation paths return numbers.

    cd /home/waas/cellseg/code/SAM2-UNet-main
    /root/miniconda3/envs/cellseg/bin/python /home/waas/cellseg/cloud/smoke_e2e.py \
        /home/waas/cellseg/ckpt/sam2_hiera_large.pt
"""
import glob
import os
import sys
import time

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/home/waas/cellseg/code/cellseg/audit")
sys.path.insert(0, "/home/waas/cellseg/code/cellseg/train")

from SAM2UNet import SAM2UNet
from evaluate import eval_one, watershed_instances


def load_image(path: str) -> np.ndarray:
    """-> (3,H,W) float32 in [0,1]; handles u8/u16 and 1/3 channels."""
    a = tifffile.imread(path)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    a = a.astype(np.float32)
    if a.max() > 255:
        a /= 65535.0
    else:
        a /= 255.0
    return np.transpose(a, (2, 0, 1))


def main() -> None:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    tiles = sorted(glob.glob("/home/waas/cellseg/data/CellBinDB/*/*/*-img.tif"))
    # pick a mid-sized tile deterministically
    path = tiles[len(tiles) // 2]
    base = path[: -len("-img.tif")]
    inst_path = base + "-instancemask.tif"

    img = load_image(path)
    gt = tifffile.imread(inst_path).astype(np.int32)
    print("tile:", os.path.basename(base), "img", img.shape, "gt", gt.shape,
          "labels", int(np.unique(gt[gt > 0]).size))

    model = SAM2UNet(ckpt).cuda().eval()
    x = torch.from_numpy(img)[None].cuda()
    t0 = time.time()
    with torch.no_grad():
        out = model(x)[0]
        prob = torch.sigmoid(out)[0, 0].float().cpu().numpy()
    print("forward %.0f ms, prob %s [%.3f, %.3f]" % ((time.time() - t0) * 1000,
                                                     prob.shape, prob.min(), prob.max()))

    # model output is at input resolution (interpolate x4 inside the model)
    pred = watershed_instances(prob)
    r = eval_one(gt, pred)
    print("pred instances:", int(pred.max()))
    print("corrected PQ %.4f (RQ %.4f SQ %.4f) | pinned PQ %.4f (RQ %.4f SQ %.4f) | dice %.4f"
          % (r["pq_corrected"], r["rq_corrected"], r["sq_corrected"],
             r["pq_pinned"], r["rq_pinned"], r["sq_pinned"], r["dice"]))
    print("merge/split (corrected):", r["merge_corrected"], r["split_corrected"])
    print("OK")


if __name__ == "__main__":
    main()
