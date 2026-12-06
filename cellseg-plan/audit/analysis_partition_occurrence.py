"""How many of the 15 partition classes actually OCCUR in the ground truth?

If nearly every all-foreground 2x2 window is a single instance ({0123}), then the
15-class joint-partition target is degenerate and the GFB head would be trained on
a near-constant label.

We also check the parallel question for the OBJECT graph: do distinct instances
ever touch at all (edge OR diagonal)? The earlier audit said 232 tiles have
diagonal contact, so let us see what that does to the window statistics.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
OUT = r"cellseg-plan/audit\analysis_partition_occurrence.json"

S8 = np.ones((3, 3), dtype=bool)


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("tiles: %d" % len(files))

    cls_all = collections.Counter()          # partition class histogram (all-fg windows)
    per_tile_multi = []                      # tiles where >1 class occurs
    n_tiles = 0
    tot_win = 0
    tot_allfg = 0
    tiles_with_two_instances_window = 0
    diag_contact_tiles = 0

    for fi, p in enumerate(files, 1):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        n_tiles += 1
        h, w = a.shape

        # 2x2 windows
        w00 = a[:-1, :-1]
        w01 = a[:-1, 1:]
        w10 = a[1:, :-1]
        w11 = a[1:, 1:]
        allfg = (w00 > 0) & (w01 > 0) & (w10 > 0) & (w11 > 0)
        tot_win += allfg.size
        tot_allfg += int(allfg.sum())

        # canonical class id for all-foreground windows: map 4 ids to equality pattern
        stack = np.stack([w00[allfg], w01[allfg], w10[allfg], w11[allfg]], axis=1)
        if stack.size:
            # equality pattern via pairwise comparisons of the 6 pairs
            sig = np.stack([
                stack[:, 0] == stack[:, 1],
                stack[:, 0] == stack[:, 2],
                stack[:, 0] == stack[:, 3],
                stack[:, 1] == stack[:, 2],
                stack[:, 1] == stack[:, 3],
                stack[:, 2] == stack[:, 3],
            ], axis=1)
            # Encode the 6-bit signature (K4 pair order) as an integer key.
            key = (sig.astype(np.int64) * (1 << np.arange(6))).sum(axis=1)
            cnt = collections.Counter(key.tolist())
            distinct = len(cnt)
            cls_all.update(cnt)
            per_tile_multi.append(distinct)
            if distinct > 1:
                tiles_with_two_instances_window += 1
        else:
            per_tile_multi.append(0)

        # object-level: do two distinct instances share a window at all?
        m = ((w00 > 0) & (w01 > 0) & (w00 != w01)) | ((w00 > 0) & (w10 > 0) & (w00 != w10)) | \
            ((w01 > 0) & (w11 > 0) & (w01 != w11)) | ((w10 > 0) & (w11 > 0) & (w10 != w11))
        md = ((w00 > 0) & (w11 > 0) & (w00 != w11)) | ((w01 > 0) & (w10 > 0) & (w01 != w10))
        if m.any() or md.any():
            diag_contact_tiles += 1

        if fi % 200 == 0 or fi == len(files):
            print("  %d/%d" % (fi, len(files)), flush=True)

    # map 6-bit signature keys to partition indices (recompute locally)
    def enum_parts(n=4):
        out = []

        def rec(cur, mx):
            if len(cur) == n:
                out.append(tuple(cur))
                return
            for lab in range(mx + 2):
                cur.append(lab)
                rec(cur, max(mx, lab))
                cur.pop()

        rec([0], 0)
        return out

    parts = enum_parts()
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    key_of = {}
    for i, p_ in enumerate(parts):
        k = 0
        for b, (u, v) in enumerate(pairs):
            if p_[u] == p_[v]:
                k |= 1 << b
        key_of[k] = i

    print()
    print("=" * 96)
    print("HOW MANY OF THE 15 PARTITION CLASSES ACTUALLY OCCUR IN THE GT?")
    print("=" * 96)
    print("  tiles: %d" % n_tiles)
    print("  all 2x2 windows: %d" % tot_win)
    print("  windows with all 4 px foreground: %d (%.2f%%)" % (
        tot_allfg, 100.0 * tot_allfg / max(tot_win, 1)))
    print("  distinct 6-bit signatures observed globally: %d" % len(cls_all))
    print("  tiles where >1 class occurs among all-fg windows: %d / %d" % (
        tiles_with_two_instances_window, n_tiles))
    print("  tiles where two distinct instances share SOME window (edge or diag): %d" % diag_contact_tiles)
    print()
    print("  class histogram (all tiles pooled):")
    for k, n in cls_all.most_common(20):
        idx = key_of.get(k, -1)
        print("    class idx %2d  count %10d  (%.4f%%)" % (
            idx, n, 100.0 * n / max(tot_allfg, 1)))
    print()
    occ = len([k for k, n in cls_all.items() if n > 0])
    print("  => %d of 15 classes occur at all" % occ)

    S = {
        "n_tiles": n_tiles,
        "all_windows": int(tot_win),
        "all_foreground_windows": int(tot_allfg),
        "distinct_classes_global": len(cls_all),
        "classes_occurring": occ,
        "tiles_with_more_than_one_class": int(tiles_with_two_instances_window),
        "tiles_with_two_instances_in_a_window": int(diag_contact_tiles),
        "class_histogram": {str(key_of.get(k, -1)): int(n) for k, n in cls_all.most_common()},
        "per_tile_distinct_class_median": float(np.median(per_tile_multi)) if per_tile_multi else 0.0,
        "per_tile_distinct_class_max": int(np.max(per_tile_multi)) if per_tile_multi else 0,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
