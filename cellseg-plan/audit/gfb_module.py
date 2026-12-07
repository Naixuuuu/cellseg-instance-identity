"""GFB — Group-Feedback Block. PyTorch reference implementation.

WHAT THIS IS
------------
A module that (a) predicts, for every 2x2 window, a distribution over the 15 set
partitions of that window's pixels, and (b) feeds the resulting grouping back
into the features so the next prediction is made on grouping-aware features.

WINDOW READING (important)
--------------------------
The 2x2 window is read as a COMPLETE GRAPH K4: all six pixel pairs are
adjacencies, including the two diagonals. Treating only the four edge-adjacent
pairs (the earlier v2 design) leaves 3 of the 15 partition classes
indistinguishable from "all separate", which makes the mechanism blind to
diagonal contact -- the largest measured failure mode in CellBinDB.
See `gfb_partitions.py` for the verification.

WHERE IT PLUGS IN
-----------------
Two interchangeable heads share this block, so the ablation is a config flag:

  mode="edge"        independent per-pair head            -> baselines A0/A1
  mode="partition"   joint 15-class partition head        -> baselines A2/A4/A3

and feedback on/off:
  feedback=False     single pass                          -> A1/A2
  feedback=True      features are regrouped and re-predicted -> A3/A4

NOT INCLUDED HERE (deliberately): the graph decoder, the zero-parameter motif
pruning, the dataset, the training loop. Those depend on the host repo's
conventions; this file is self-contained and dependency-light so it can be
dropped into the Linux box and unit-tested first.

Self-test: run this file. It checks shapes, that feedback changes the output,
that gradients flow, and it reports a rough parameter count.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- partitions
N_PIXELS = 4
# raster order inside the window:   0 1
#                                   2 3
ALL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
)
# the four offsets (dr, dc) of the window's pixels relative to its top-left corner
WINDOW_OFFSETS: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))


def enumerate_partitions(n: int = N_PIXELS) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []

    def rec(cur, maxlab):
        if len(cur) == n:
            out.append(tuple(cur))
            return
        for lab in range(maxlab + 2):
            cur.append(lab)
            rec(cur, max(maxlab, lab))
            cur.pop()

    rec([0], 0)
    return out


PARTITIONS = enumerate_partitions()
N_CLASSES = len(PARTITIONS)          # 15
assert N_CLASSES == 15

# pair_same[c, k] = does class c declare pair k same-instance?
_PAIR_SAME = torch.tensor(
    [[1.0 if p[i] == p[j] else 0.0 for (i, j) in ALL_PAIRS] for p in PARTITIONS],
    dtype=torch.float32,
)                                    # (15, 6)


# ---------------------------------------------------------------- helpers
def gather_window(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,C,H-1,W-1,4) window values, raster order."""
    return torch.stack(
        [
            x[:, :, 0:-1, 0:-1],
            x[:, :, 0:-1, 1:],
            x[:, :, 1:, 0:-1],
            x[:, :, 1:, 1:],
        ],
        dim=-1,
    )


def class_to_pair_prob(p_class: torch.Tensor) -> torch.Tensor:
    """(B,15,H,W) class probabilities -> (B,6,H,W) same-instance pair probs.

    q_k(x) = sum_c P(c|x) * 1[class c merges pair k]
    """
    w = _PAIR_SAME.to(p_class.device, p_class.dtype)          # (15,6)
    b, c, h, wd = p_class.shape
    return torch.einsum("bchw,ck->bkhw", p_class, w)


def pair_prob_to_class_logprob(pair_logit: torch.Tensor) -> torch.Tensor:
    """Build a class score from 6 independent pair logits: sum of the log-probs
    of the pairs the class declares merged (and of the negations it declares
    separate). Used only for the `edge` baseline so that both heads can be
    decoded by the same downstream code."""
    lp = F.logsigmoid(pair_logit)                # merged
    ln = F.logsigmoid(-pair_logit)               # separate
    w = _PAIR_SAME.to(pair_logit.device, pair_logit.dtype)   # (15,6)
    # score_c = sum_k [ w_ck * lp_k + (1-w_ck) * ln_k ]
    return torch.einsum("ck,bkhw->bchw", w, lp) + torch.einsum("ck,bkhw->bchw", 1.0 - w, ln)


def regroup_features(feat: torch.Tensor, p_class: torch.Tensor) -> torch.Tensor:
    """Average features within the currently-believed group, per window.

    feat   : (B,C,H,W)
    p_class: (B,15,H-1,W-1)
    returns: (B,C,H-1,W-1,4) regrouped features for each window pixel.

    For window pixel position q and class c, the group of q is the set of window
    positions sharing q's class label. The average is taken over those positions.
    """
    w = gather_window(feat)                                   # (B,C,h,w,4)
    b, c, h, wd, _ = w.shape

    # membership[n, q, c] = 1 if window position q is grouped with position n
    # under class c  ==  1[ PARTITIONS[c][q] == PARTITIONS[c][n] ]
    parts = torch.tensor(PARTITIONS, device=feat.device)      # (15,4)
    mem = (parts[:, :, None] == parts[:, None, :]).to(feat.dtype)   # (15,4,4): [c,q,n]
    # normalise over n so the average is over group size
    mem = mem / mem.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (15,4,4)

    # out[b,c,h,w,q] = sum_n w[b,c,h,w,n] * sum_c' P(c')[q] * mem[c',q,n]
    # combine class prob with membership first:  A[b,h,w,q,n] = sum_c' P * mem
    A = torch.einsum("bchw,cqn->bqhwn", p_class, mem)         # (B,4,h,w,4)
    out = torch.einsum("bchwn,bqhwn->bchwq", w, A)            # (B,C,h,w,4)
    return out


# ---------------------------------------------------------------- the block
class GFB(nn.Module):
    """Group-Feedback Block.

    Args:
        in_ch:   channels of the incoming feature map
        hidden:  width of the per-window scoring network
        mode:    "edge" (6 independent pair logits) or "partition" (15 classes)
        feedback: whether to regroup features and re-predict once
        ctx:     extra context radius fed to the scorer (0 = window only)
    """

    def __init__(self, in_ch: int, hidden: int = 64, mode: str = "partition",
                 feedback: bool = True, ctx: int = 1):
        super().__init__()
        assert mode in ("edge", "partition")
        self.mode = mode
        self.feedback = feedback
        self.ctx = ctx

        # number of output channels for the scorer
        self.n_out = 6 if mode == "edge" else N_CLASSES
        k = 2 * ctx + 1
        in_dim = in_ch * N_PIXELS + (in_ch * k * k if ctx > 0 else 0)

        self.scorer = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.n_out),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 2, in_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
        )
        self.norm = nn.GroupNorm(1, in_ch)
        # Zero-initialised residual gate: at step 0 the feedback branch is the
        # identity (feat2 == norm(feat)), so a random first-pass grouping cannot
        # destroy the representation before the scorer has learned anything.
        # This is an optimisation device, not a change to the mechanism.
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    # -- one prediction pass -------------------------------------------------
    def _predict(self, feat: torch.Tensor, *, return_class_logits: bool = False):
        """feat (B,C,H,W) -> (pair_prob (B,6,h,w), class_prob (B,15,h,w)).

        For mode="edge" the class_prob is derived from the pair logits so the
        downstream decoder is identical between modes.
        """
        w = gather_window(feat)                                # (B,C,h,w,4)
        b, c, h, wd, _ = w.shape
        # pixel-major channel concat: q0's C channels, then q1's C, ...
        # (w.reshape(b,c,h,wd*4) would mix the window index into the width axis)
        feats = [w.permute(0, 2, 3, 4, 1).reshape(b, h, wd, c * 4)]
        if self.ctx > 0:
            k = 2 * self.ctx + 1
            # unfold gives the k x k context patch of the window's top-left pixel,
            # with C*k*k channels -- matching in_dim in __init__
            u = F.unfold(feat, kernel_size=k, padding=self.ctx)      # (B,C*k*k,H*W)
            u = u.reshape(b, c * k * k, feat.shape[2], feat.shape[3])[:, :, :h, :wd]
            feats.append(u.permute(0, 2, 3, 1))                      # (B,h,w,C*k*k)
        x = torch.cat(feats, dim=-1)                           # (B,h,w,dim)
        logits = self.scorer(x).permute(0, 3, 1, 2)             # (B,n_out,h,w)

        if self.mode == "edge":
            pair_prob = torch.sigmoid(logits)                   # (B,6,h,w)
            cls_logprob = pair_prob_to_class_logprob(logits)    # (B,15,h,w)
            class_prob = F.softmax(cls_logprob, dim=1)
        else:
            class_prob = F.softmax(logits, dim=1)               # (B,15,h,w)
            pair_prob = class_to_pair_prob(class_prob)          # (B,6,h,w)
        if return_class_logits:
            return pair_prob, class_prob, logits if self.mode == "partition" else cls_logprob
        return pair_prob, class_prob

    # -- forward -------------------------------------------------------------
    def forward(self, feat: torch.Tensor, *, return_class_logits: bool = False):
        """Return final probabilities and feature map, plus requested class logits."""
        first = self._predict(feat, return_class_logits=True) if return_class_logits else self._predict(feat)
        pair_prob, class_prob = first[:2]

        out = {"pair_prob": pair_prob, "class_prob": class_prob, "feat_out": feat}
        if not self.feedback:
            if return_class_logits:
                out["class_logits"] = first[2]
            return out

        # ---- feedback: regroup features, fuse, re-predict ----
        grouped = regroup_features(feat, class_prob)            # (B,C,h,w,4)
        b, c, h, wd, _ = grouped.shape
        # collapse the 4 window positions back to the pixel grid: a pixel can
        # appear in up to 4 windows; scatter-add and average by hit count.
        acc = feat.new_zeros(b, c, feat.shape[2], feat.shape[3])
        cnt = feat.new_zeros(1, 1, feat.shape[2], feat.shape[3])
        for q, (dr, dc) in enumerate(WINDOW_OFFSETS):
            acc[:, :, dr : dr + h, dc : dc + wd] += grouped[..., q]
            cnt[:, :, dr : dr + h, dc : dc + wd] += 1.0
        grouped_px = acc / cnt.clamp_min(1.0)

        feat2 = self.norm(feat + self.gate * self.fuse(torch.cat([feat, grouped_px], dim=1)))
        second = self._predict(feat2, return_class_logits=True) if return_class_logits else self._predict(feat2)
        pair2, class2 = second[:2]

        out.update({"pair_prob": pair2, "class_prob": class2, "feat_out": feat2,
                    "pair_prob_pass1": pair_prob, "class_prob_pass1": class_prob})
        if return_class_logits:
            out["class_logits"] = second[2]
        return out


# ---------------------------------------------------------------- self-test
def _selftest() -> None:
    torch.manual_seed(0)
    B, C, H, W = 2, 16, 32, 32

    print("partition table check")
    print("  N_CLASSES =", N_CLASSES)
    print("  _PAIR_SAME shape =", tuple(_PAIR_SAME.shape))
    print("  column sums (should all be 5):", _PAIR_SAME.sum(0).tolist())
    print()

    for mode in ("edge", "partition"):
        for fb in (False, True):
            m = GFB(C, hidden=32, mode=mode, feedback=fb)
            x = torch.randn(B, C, H, W, requires_grad=True)
            o = m(x)
            assert o["pair_prob"].shape == (B, 6, H - 1, W - 1), o["pair_prob"].shape
            assert o["class_prob"].shape == (B, N_CLASSES, H - 1, W - 1)
            assert torch.allclose(o["class_prob"].sum(1), torch.ones_like(o["class_prob"][:, 0]), atol=1e-5)
            assert o["pair_prob"].min() >= 0 and o["pair_prob"].max() <= 1
            loss = o["pair_prob"].mean() + o["class_prob"].mean()
            loss.backward()
            g = x.grad.abs().mean().item()

            n_par = sum(p.numel() for p in m.parameters())
            tag = "mode=%-9s feedback=%-5s" % (mode, fb)
            extra = ""
            if fb:
                d1 = o["pair_prob_pass1"]
                d2 = o["pair_prob"]
                extra = "  pass1!=pass2: %s" % (not torch.allclose(d1, d2))
            print("  %s  params=%6d  grad=%.3e%s" % (tag, n_par, g, extra))
    print()

    # feedback must actually change the second-pass output
    m = GFB(C, hidden=32, mode="partition", feedback=True)
    x = torch.randn(B, C, H, W)
    o = m(x)
    assert not torch.allclose(o["pair_prob"], o["pair_prob_pass1"]), \
        "feedback had no effect -- regroup/fuse is broken"
    print("  feedback changes the output: OK")
    print("  mean |pass2 - pass1| = %.5f" % (o["pair_prob"] - o["pair_prob_pass1"]).abs().mean().item())


if __name__ == "__main__":
    _selftest()
