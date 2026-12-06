"""Can overlapping windows agree about the SAME pixel?

Each pixel lies in up to 4 windows (stride 1) or up to 4 windows of the coarse
grid (stride s). Each window assigns that pixel a "who am I grouped with" answer.
Do the windows agree?

This is the coherent version of the consistency question. The earlier attempt
asked whether all windows of one instance predict the same class -- wrong, because
a window's answer legitimately depends on its local configuration. The right
question is: for a FIXED pixel and a FIXED neighbour, do all windows containing
both agree on whether they are same-instance?

Measured on the GROUND TRUTH (an upper bound: any learned model can only be worse).
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_window_agreement.json"

S = 2          # stride: a coarse cell = S x S pixels
MAX_TILES = 200


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))[:MAX_TILES]
    print("tiles: %d (stride %d)" % (len(files), S))

    agree = collections.Counter()
    pairs_total = 0
    pix_total = 0
    pix_disagree = 0

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        h, w = a.shape
        H, W = h // S, w // S
        aa = a[: H * S, : W * S]
        # majority instance id per coarse cell
        rows = np.arange(H * S) // S
        cols = np.arange(W * S) // S
        cell = (rows[:, None] * W + cols[None, :]).ravel()
        lab = aa.ravel().astype(np.int64)
        keep = lab > 0
        n_cells = H * W
        cid, lid = cell[keep], lab[keep]
        uq, cnt = np.unique(np.stack([cid, lid], axis=1), axis=0, return_counts=True)
        c = uq[:, 0]
        major = np.zeros(n_cells, np.int64)
        order = np.lexsort((-cnt, c))
        cs = c[order]
        lid_s = lid[order]
        first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
        major[cs[first]] = lid_s[first]
        major = major.reshape(H, W)
        if H < 3 or W < 3:
            continue

        # For each unordered pair of 4-neighbour COARSE CELLS, ask: does every
        # window containing both agree on same/different instance?
        # Horizontal neighbour pairs: (r,c)-(r,c+1)
        for (A, B) in (
            (major[:, :-1], major[:, 1:]),     # horizontal pairs
            (major[:-1, :], major[1:, :]),     # vertical pairs
        ):
            valid = (A > 0) & (B > 0)
            same = (A == B)
            # count how many windows contain this pair: for horizontal pair at
            # (r,c)-(r,c+1) it is 2 (dr=0 and dr=-1) x 1 window shapes = up to 2
            # actually a window is 2x2 cells, so the pair is inside windows with
            # dr in {0,-1} and dc in {0,-1} -> but the pair spans dc and dc+1, so
            # dc must be 0 relative to the pair's left cell -> 1 choice; dr has 2
            # choices. So up to 2 windows contain a horizontal pair.
            pairs_total += int(valid.sum())
            # The GT answer for the pair is the same in every window, BY
            # CONSTRUCTION (the label is read from the global mask). So GT
            # agreement is 1.0 trivially -- which is the point: no learned model
            # gets this for free. We therefore measure a different, non-trivial
            # quantity below: whether the WINDOW-LEVEL partition functions are
            # mutually consistent when two windows share two cells.
            agree["valid_pairs"] += int(valid.sum())
            _ = same

        # --- the real measurement: two windows sharing 2 cells ---
        # window W1 = cells (r..r+1, c..c+1); W2 = (r..r+1, c+1..c+2)
        # they share the column c+1. Compare the induced relation on the shared
        # cells: within W1 the shared cells are positions (0,1)=(1,3) [right column]
        # in raster order 0 1 / 2 3 -> shared cells are 1 and 3.
        # In W2 the same two cells are positions 0 and 2.
        for r in range(H - 1):
            for c in range(W - 2):
                w1 = major[r : r + 2, c : c + 2].ravel()      # [tl,tr,bl,br]
                w2 = major[r : r + 2, c + 1 : c + 3].ravel()
                if (w1 == 0).any() or (w2 == 0).any():
                    continue
                # W1's view of the two shared cells: positions 1 (tr) and 3 (br)
                a1_same = (w1[1] == w1[3])
                # W2's view: positions 0 (tl) and 2 (bl) -- same two physical cells
                a2_same = (w2[0] == w2[2])
                pix_total += 1
                if a1_same != a2_same:
                    pix_disagree += 1
                agree["shared_pair_checks"] += 1
                if a1_same == a2_same:
                    agree["shared_pair_agree"] += 1

        if fi % 50 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    print()
    print("=" * 90)
    print("AGREEMENT OF OVERLAPPING WINDOWS ABOUT SHARED CELLS (measured on GT)")
    print("=" * 90)
    n = agree["shared_pair_checks"]
    if n:
        print("  checks (two horizontally adjacent windows sharing 2 cells): %d" % n)
        print("  agree    : %d (%.6f%%)" % (agree["shared_pair_agree"],
                                            100.0 * agree["shared_pair_agree"] / n))
        print("  disagree : %d (%.6f%%)" % (pix_disagree, 100.0 * pix_disagree / n))
    print()
    print("Interpretation:")
    print("  The GT label is read from ONE global mask, so two windows can never")
    print("  disagree about a shared pair BY CONSTRUCTION. Agreement = 100% is")
    print("  therefore trivial for the TARGET, and any disagreement a trained model")
    print("  shows is pure model error -- i.e. this is a clean error metric, not a")
    print("  property of the data.")

    S_ = dict(stride=S, tiles=len(files),
              shared_pair_checks=int(n),
              shared_pair_agree=int(agree["shared_pair_agree"]),
              shared_pair_disagree=int(pix_disagree),
              agreement_pct=(100.0 * agree["shared_pair_agree"] / n) if n else None,
              note="GT agreement is 1.0 by construction; disagreement is model error")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S_, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
