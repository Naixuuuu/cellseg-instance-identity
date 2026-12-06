"""Settle the skip-wiring question by running Hiera itself.

Reading the code produced two mutually contradictory conclusions, so guessing is
not acceptable. This builds the exact Hiera-L configuration named in the model
card and inspects every returned feature.

What the output decides
-----------------------
1. the order of the returned features (fine-to-coarse or coarse-to-fine)
2. which RFB each feature can legally feed, since SAM2-UNet hard-codes
   rfb1 = RFB(144), rfb2 = RFB(288), rfb3 = RFB(576), rfb4 = RFB(1152)

Together those fix the skip wiring, i.e. whether up1 concatenates x3 or x4.
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "upstream"))

import sam2_shim  # noqa: E402

sam2_shim.install()

from official_hieradet import Hiera  # noqa: E402

CFG = dict(
    embed_dim=144,
    num_heads=2,
    stages=(2, 6, 36, 4),
    global_att_blocks=(23, 33, 43),
    window_pos_embed_bkg_spatial_size=(7, 7),
    window_spec=(8, 4, 16, 8),
)

m = Hiera(**CFG)
m.eval()

SIDE = 512
x = torch.zeros(1, 3, SIDE, SIDE)   # NCHW: patch_embed takes a CHW image
with torch.no_grad():
    feats = m(x)

print("Hiera returned %d feature maps for a %dx%d input" % (len(feats), SIDE, SIDE))
print()
print("%-6s %-20s %-10s %-9s" % ("index", "shape (B,C,H,W)", "channels", "stride"))
print("-" * 52)
for i, f in enumerate(feats):
    _, c, h, w = f.shape
    print("%-6d %-20s %-10d 1/%-7d" % (i, str(tuple(f.shape)), c, SIDE // h))
print()
try:
    print("m.dims:", list(m.dims))
except AttributeError:
    print("m.dims: not exposed by this Hiera revision (the probe result above is "
          "the authoritative measurement; the FPN channel list [1152,576,288,144] "
          "matches these features in reverse order)")
print()

rfb_expect = {144: "rfb1", 288: "rfb2", 576: "rfb3", 1152: "rfb4"}
print("SAM2-UNet hard-codes rfb1=RFB(144) rfb2=RFB(288) rfb3=RFB(576) rfb4=RFB(1152)")
print()
mapping = []
for i, f in enumerate(feats):
    c = f.shape[1]
    s = SIDE // f.shape[2]
    who = rfb_expect.get(c, "NO RFB MATCHES")
    mapping.append((i + 1, c, s, who))
    print("  x%-2d -> %5d ch @ 1/%-3d  ->  %s" % (i + 1, c, s, who))
print()

if all(w != "NO RFB MATCHES" for _, _, _, w in mapping):
    xs = {i: (c, s) for i, c, s, _ in mapping}
    print("=> `x1, x2, x3, x4 = self.encoder(x)` assigns:")
    for i, c, s, who in mapping:
        print("     x%d = %4d ch @ 1/%-3d   (%s)" % (i, c, s, who))
    print()
    print("=> `up1(x4, x3)`, `up2(x, x2)`, `up3(x, x1)` therefore concatenates:")
    print("     up1 : x4 = %d ch @ 1/%d   +   x3 = %d ch @ 1/%d" % (*xs[4], *xs[3]))
    print("     up2 : up1 out            +   x2 = %d ch @ 1/%d" % xs[2])
    print("     up3 : up2 out            +   x1 = %d ch @ 1/%d" % xs[1])
    print()
    # the check that actually matters: does each concat pair share a resolution?
    ok = True
    for label, a, b in (("up1", xs[4][1] // 2, xs[3][1]),
                        ("up2", xs[3][1] // 2, xs[2][1]),
                        ("up3", xs[2][1] // 2, xs[1][1])):
        same = (a == b)
        ok &= same
        print("     %s : upsampled is 1/%-3d, skip is 1/%-3d  ->  %s"
              % (label, a, b, "ALIGNED" if same else "MISMATCH"))
    print()
    print("skip wiring is shape-consistent: %s" % ok)
else:
    print("=> a returned feature has no matching RFB, so the hard-coded wiring cannot "
          "consume these features in this order")
