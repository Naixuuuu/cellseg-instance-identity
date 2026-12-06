"""Show, on real CellBinDB data, how the 2x2 ground-truth partition is read off
the INSTANCE mask (not the semantic mask).

Window semantics used here
--------------------------
The GFB window is a 2x2 block of PIXELS, and background pixels are real members
of the window. So the supervised partition is NOT restricted to the 15 partitions
of a 4-element set: any pixel may also be flagged 'background', which is a 5th
possible state. That gives 15 (all foreground) + mixed cases.

Because the 15-class head can only emit all-foreground partitions, the practical
recipe is:

    supervise the 15-class head only on windows whose 4 pixels are ALL foreground;
    let the semantic head own the foreground/background decision.

This script prints real examples of each situation so the choice is visible.
"""
from __future__ import annotations

import collections
import glob
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"


def enumerate_partitions(n=4):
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


PARTS = enumerate_partitions()
IDX = {p: i for i, p in enumerate(PARTS)}


def describe(p):
    g = {}
    for i, lab in enumerate(p):
        g.setdefault(lab, []).append(i)
    return " ".join("{" + "".join(str(x) for x in g[k]) + "}" for k in sorted(g))


def canonical(vals):
    """4 instance ids -> ('bg' positions, canonical all-fg partition or None).

    Only EQUALITY of ids is used; ids 0 mean background.
    """
    bg = tuple(i for i, v in enumerate(vals) if v == 0)
    lab_of, out = {}, []
    for v in vals:
        if v == 0:
            out.append(None)
        else:
            k = int(v)
            lab_of.setdefault(k, len(lab_of))
            out.append(lab_of[k])
    if bg:
        return bg, None
    return (), tuple(out)


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    target = None
    for p in files:
        a = tifffile.imread(p).astype(np.int32, copy=False)
        n = int(np.unique(a[a > 0]).size)
        if 80 <= n <= 200:
            target = (p, a)
            break
    path, a = target
    base = os.path.basename(path).split("__", 1)[-1]
    h, w = a.shape

    print("tile: %s" % base)
    print("shape %s  dtype %s  instances %d" % (a.shape, a.dtype, np.unique(a[a > 0]).size))
    print()
    print("window pixel order (raster):   0 1")
    print("                               2 3")
    print()

    # ---------- A. windows where two DIFFERENT instances touch only diagonally
    print("=" * 100)
    print("A. 两个不同实例【只在对角相接】的窗口")
    print("=" * 100)
    shown = 0
    for r in range(h - 1):
        for c in range(w - 1):
            win = [a[r, c], a[r, c + 1], a[r + 1, c], a[r + 1, c + 1]]
            if any(v == 0 for v in win):
                continue
            diag_diff = (win[0] != win[3]) or (win[1] != win[2])
            edge_diff = (win[0] != win[1]) or (win[0] != win[2]) or (win[1] != win[3]) or (win[2] != win[3])
            if diag_diff and not edge_diff:
                _, p = canonical(win)
                print("  (r=%3d,c=%3d) 实例编号 %-20s → 分组 idx %2d  %s"
                      % (r, c, str(win), IDX[p], describe(p)))
                shown += 1
                if shown >= 5:
                    break
        if shown >= 5:
            break
    if shown == 0:
        print("  (本图未找到)")
    print()

    # ---------- B. a normal interior window
    print("=" * 100)
    print("B. 一个普通窗口(全前景)")
    print("=" * 100)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            win = [a[r, c], a[r, c + 1], a[r + 1, c], a[r + 1, c + 1]]
            if all(v > 0 for v in win):
                _, p = canonical(win)
                print("  (r=%d,c=%d) 实例编号 %-20s → 分组 idx %2d  %s"
                      % (r, c, str(win), IDX[p], describe(p)))
                break
        else:
            continue
        break
    print()

    # ---------- C. a window containing background
    print("=" * 100)
    print("C. 含背景像素的窗口 —— 这类不能喂给 15 类头")
    print("=" * 100)
    cnt_bg = 0
    for r in range(h - 1):
        for c in range(w - 1):
            win = [a[r, c], a[r, c + 1], a[r + 1, c], a[r + 1, c + 1]]
            nfg = sum(1 for v in win if v > 0)
            if 0 < nfg < 4:
                bg, _ = canonical(win)
                print("  (r=%d,c=%d) 实例编号 %-20s → 背景位置 %s"
                      % (r, c, str(win), str(bg)))
                cnt_bg += 1
                if cnt_bg >= 3:
                    break
        if cnt_bg >= 3:
            break
    print()

    # ---------- D. class distribution over the tile
    print("=" * 100)
    print("D. 全图 15 类分组的分布(只统计 4 个像素全为前景的窗口)")
    print("=" * 100)
    cnt = collections.Counter()
    tot = 0
    tot_win = 0
    for r in range(h - 1):
        for c in range(w - 1):
            win = [a[r, c], a[r, c + 1], a[r + 1, c], a[r + 1, c + 1]]
            tot_win += 1
            if any(v == 0 for v in win):
                continue
            _, p = canonical(win)
            cnt[IDX[p]] += 1
            tot += 1
    print("  全部窗口 %d;其中 4 像素全为前景的 %d (%.1f%%)" % (tot_win, tot, 100.0 * tot / tot_win))
    print("  这 %d 个窗口的类别分布:" % tot)
    for idx, n in cnt.most_common(10):
        print("     idx %2d  %-22s %6d  (%5.1f%%)" % (
            idx, describe(PARTS[idx]), n, 100.0 * n / max(tot, 1)))
    print()
    print("  注:整个 15 类中,本图实际出现了 %d 类" % len(cnt))


if __name__ == "__main__":
    main()
