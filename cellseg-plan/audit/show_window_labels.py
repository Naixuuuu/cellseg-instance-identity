"""Demonstrate, on real data, how per-window GT partitions are derived and why
overlapping windows need no coordination.

Setup: a stride-2 grid (each grid cell = a 2x2 pixel block). Each cell gets the
MAJORITY instance id of its pixels. Then we read 2x2 windows of CELLS.

The point of the demo:
  * each window's label is read independently from the SAME global instance mask
  * overlapping windows therefore agree about shared cells AUTOMATICALLY -- no
    cross-window bookkeeping is needed
  * the label is a function of the window's location, nothing else
"""
from __future__ import annotations

import glob
import os

import numpy as np
import tifffile

INST = r"cellseg-plan/audit\instances"
S = 2  # stride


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


def desc(p):
    g = {}
    for i, lab in enumerate(p):
        g.setdefault(lab, []).append(i)
    return " ".join("{" + "".join(str(x) for x in g[k]) + "}" for k in sorted(g))


def to_partition(vals):
    """4 cell majority-ids -> ('none'/class index, canonical tuple)."""
    lab_of, out = {}, []
    for v in vals:
        if v == 0:
            return None, None
        k = int(v)
        lab_of.setdefault(k, len(lab_of))
        out.append(lab_of[k])
    return IDX[tuple(out)], tuple(out)


def coarse_majority(a, s):
    """stride-s majority instance id per cell, plus a mixed flag."""
    h, w = a.shape
    H, W = h // s, w // s
    aa = a[: H * s, : W * s]
    rows = np.arange(H * s) // s
    cols = np.arange(W * s) // s
    cell = (rows[:, None] * W + cols[None, :]).ravel()
    lab = aa.ravel().astype(np.int64)
    keep = lab > 0
    pairs = np.stack([cell[keep], lab[keep]], axis=1)
    uniq, cnt = np.unique(pairs, axis=0, return_counts=True)
    cid, lid = uniq[:, 0], uniq[:, 1]
    n_cells = H * W
    major = np.zeros(n_cells, np.int64)
    nlab = np.zeros(n_cells, np.int64)
    order = np.lexsort((-cnt, cid))
    cid_s, lid_s = cid[order], lid[order]
    first = np.ones(len(cid_s), bool)
    first[1:] = cid_s[1:] != cid_s[:-1]
    major[cid_s[first]] = lid_s[first]
    np.add.at(nlab, cid, 1)
    return major.reshape(H, W), (nlab > 1).reshape(H, W)


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    target = None
    for p in files:
        a = tifffile.imread(p).astype(np.int32, copy=False)
        n = int(np.unique(a[a > 0]).size)
        if 60 <= n <= 160:
            target = (p, a)
            break
    path, a = target
    print("tile: %s" % os.path.basename(path).split("__", 1)[-1])
    print("stride s = %d  ->  each grid cell covers %dx%d pixels" % (S, S, S))
    print()

    major, mixed = coarse_majority(a, S)
    H, W = major.shape
    print("coarse grid: %d x %d cells" % (H, W))
    print("cells that MIX >1 instance: %d (%.3f%%)" % (
        int(mixed.sum()), 100.0 * mixed.mean()))
    print()

    # ---------- print a small patch of the coarse grid ----------
    r0, c0 = H // 3, W // 3
    R, C = 5, 7
    print("a %dx%d patch of the coarse grid (cell = majority instance id)" % (R, C))
    print("-" * 78)
    for r in range(r0, r0 + R):
        row = []
        for c in range(c0, c0 + C):
            v = major[r, c]
            m = "*" if mixed[r, c] else " "
            row.append("%4d%s" % (v, m))
        print("   " + "".join(row))
    print("   (* = cell mixes more than one instance -> ambiguous, exclude)")
    print()

    # ---------- the overlapping windows ----------
    print("all 2x2 windows over that patch, with their INDEPENDENT labels")
    print("-" * 78)
    print("%-12s %-26s %-10s %s" % ("window(r,c)", "cell instance ids", "class", "partition"))
    for r in range(r0, r0 + R - 1):
        for c in range(c0, c0 + C - 1):
            vals = [major[r, c], major[r, c + 1], major[r + 1, c], major[r + 1, c + 1]]
            mx = mixed[r, c] or mixed[r, c + 1] or mixed[r + 1, c] or mixed[r + 1, c + 1]
            idx, p = to_partition(vals)
            if mx:
                tagstr = "AMBIG"
            elif idx is None:
                tagstr = "empty"
            else:
                tagstr = str(idx)
            print("(r=%d,c=%d)    %-26s %-10s %s" % (
                r, c, str(vals), tagstr, desc(p) if p else "-"))
    print()

    # ---------- the key demonstration: shared cells get consistent treatment ----------
    print("=" * 78)
    print("关键演示:相邻两个窗口共用 2 个格子,它们各自独立读标签,结果自动一致")
    print("=" * 78)
    r, c = r0 + 1, c0 + 1
    wa = [major[r, c], major[r, c + 1], major[r + 1, c], major[r + 1, c + 1]]
    wb = [major[r, c + 1], major[r, c + 2], major[r + 1, c + 1], major[r + 1, c + 2]]
    print("  窗口 A (r=%d,c=%d): 格子编号 %s" % (r, c, wa))
    print("  窗口 B (r=%d,c=%d): 格子编号 %s" % (r, c + 1, wb))
    print()
    print("  共用格子: (r=%d,c=%d)=%d 和 (r=%d,c=%d)=%d" % (
        r, c + 1, major[r, c + 1], r + 1, c + 1, major[r + 1, c + 1]))
    print()
    ia, _ = to_partition(wa)
    ib, _ = to_partition(wb)
    print("  A 的分组类别 = %s,B 的分组类别 = %s" % (ia, ib))
    print()
    print("  两个窗口对【共用格子】的判定是否相容?")
    sa = [wa[1], wa[3]]      # shared cells as they appear in A
    sb = [wb[0], wb[2]]      # same cells as they appear in B
    print("    A 认为这两个共用格子 %s" % ("同一实例" if sa[0] == sa[1] else "不同实例"))
    print("    B 认为这两个共用格子 %s" % ("同一实例" if sb[0] == sb[1] else "不同实例"))
    print("    一致? %s   <- 因为两边读的是同一张全局掩膜,不需要任何协商"
          % ("是" if (sa[0] == sa[1]) == (sb[0] == sb[1]) else "否"))
    print()
    print("=" * 78)
    print("结论:每个窗口的标签 = f(该窗口的4个格子的实例编号),只依赖全局掩膜。")
    print("     窗口之间不需要传递信息,也就不存在\"跨窗口标签重复/冲突\"的问题。")
    print("     跨窗口一致性由 ① 全局掩膜 ② 窗口重叠 ③ 最后的分组步骤 三层负责。")
    print("=" * 78)


if __name__ == "__main__":
    main()
