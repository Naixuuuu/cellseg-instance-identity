"""Settle the skip-wiring question by running Hiera itself.

Reading the code gave two mutually contradictory conclusions, so guessing is not
acceptable. This builds the exact Hiera-L configuration named in the model card
(embed_dim 144, stages [2,6,36,4], global_att_blocks [23,33,43], window_spec
[8,4,16,8]) and inspects the shape of every feature it returns.

Two things are decided by the output:

  1. the order of the returned features (fine-to-coarse or coarse-to-fine)
  2. which RFB each feature can legally feed, since SAM2-UNet hard-codes
     rfb1 = RFB(144), rfb2 = RFB(288), rfb3 = RFB(576), rfb4 = RFB(1152)

Together those fix the skip wiring: whether up1 takes x3 or x4, and so on.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, r"cellseg-plan/audit\upstream")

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

x = torch.zeros(1, 512, 512, 3)
with torch.no_grad():
    feats = m(x)

print("Hiera returned %d feature maps for a 512x512 input" % len(feats))
print()
print("%-6s %-16s %-10s %-10s" % ("index", "shape (B,C,H,W)", "channels", "stride"))
print("-" * 48)
for i, f in enumerate(feats):
    _, c, h, w = f.shape
    print("%-6d %-16s %-10d 1/%-8d" % (i, str(tuple(f.shape)), c, 512 // h))
print()

print("m.dims (the attribute the FPN reads):", list(m.dims))
print()

# Which RFB can consume which feature?
rfb_expect = {144: "rfb1", 288: "rfb2", 576: "rfb3", 1152: "rfb4"}
print("SAM2-UNet hard-codes: rfb1=RFB(144) rfb2=RFB(288) rfb3=RFB(576) rfb4=RFB(1152)")
print()
mapping = []
for i, f in enumerate(feats):
    c = f.shape[1]
    who = rfb_expect.get(c, "NO RFB MATCHES")
    mapping.append((i, c, 512 // f.shape[2], who))
    print("  x%d  ->  %4d ch @ 1/%-3d   ->  %s" % (i + 1, c, 512 // f.shape[2], who))
print()

ok = all(w != "NO RFB MATCHES" for _, _, _, w in mapping)
print("every returned feature matches an RFB: %s" % ok)
if ok:
    print()
    print("=> SAM2-UNet's `x1, x2, x3, x4 = self.encoder(x)` therefore assigns:")
    for i, c, s, who in mapping:
        print("     x%d = %4d ch @ 1/%-3d  ->  %s" % (i + 1, c, s, who))
    print()
    print("=> and `up1(x4, x3) up2(x, x2) up3(x, x1)` consumes, in order:")
    xs = {i + 1: (c, s) for i, c, s, _ in mapping}
    for name, a, b in (("up1", 4, 3), ("up2", None, 2), ("up3", None, 1)):
        ta = "previous up output" if a is None else "x%d = %d ch @ 1/%d" % (a, *xs[a])
        print("     %s : %-26s concat x%d = %d ch @ 1/%d" % (name, ta, b, *xs[b]))
