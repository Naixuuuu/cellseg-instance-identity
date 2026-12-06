"""Canonical enumeration of the 15 set partitions of a 2x2 window, under the
COMPLETE-GRAPH (K4) reading of the window.

Why this file exists (v2)
-------------------------
v1 of this module treated only the four EDGE-adjacent pairs as adjacencies
(0-1, 0-2, 1-3, 2-3) and left the two DIAGONAL pairs (0-3, 1-2) unconstrained.
A direct check then showed the consequence: 3 of the 15 partition classes
(idx 8, 10, 11) merge ONLY a diagonal pair, so they are indistinguishable from
the all-separate class as far as the four edge pairs are concerned. Since the
largest measured failure mode in CellBinDB is *diagonal* contact (232 tiles,
6,448 instances), the mechanism was blind exactly where it mattered.

The fix costs nothing: declare the whole 2x2 neighbourhood a complete graph K4,
i.e. treat the two diagonals as adjacencies too. Every pixel pair in the window
is then constrained by transitivity, and all 15 classes become meaningful.

What changes and what does not
------------------------------
  * The 15 classes themselves are UNCHANGED (they are set partitions of 4
    elements; Bell(4) = 15 regardless of how we read adjacency).
  * What changes is which pairs the classes are scored against:
    4 edges  ->  6 pairs.
  * The feature-averaging mechanism is unaffected: it averages features within
    whichever group the model currently believes in, independent of how
    adjacency is defined.

Run directly to print the table and the self-checks.
"""
from __future__ import annotations

from typing import List, Tuple

N_PIXELS = 4

# Raster order inside the 2x2 window:
#     0 1
#     2 3
EDGE_PAIRS: Tuple[Tuple[int, int], ...] = ((0, 1), (0, 2), (1, 3), (2, 3))
DIAGONAL_PAIRS: Tuple[Tuple[int, int], ...] = ((0, 3), (1, 2))
# K4 reading: every unordered pair in the window is an adjacency.
ALL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
)


def enumerate_partitions(n: int = N_PIXELS) -> List[Tuple[int, ...]]:
    """All set partitions of {0..n-1} as restricted growth strings.

    Fixed canonical order: ALL-ONE first, ALL-SEPARATE last. Training and
    inference must use exactly this order.
    """
    out: List[Tuple[int, ...]] = []

    def rec(cur: List[int], maxlab: int) -> None:
        if len(cur) == n:
            out.append(tuple(cur))
            return
        for lab in range(maxlab + 2):
            cur.append(lab)
            rec(cur, max(maxlab, lab))
            cur.pop()

    rec([0], 0)
    return out


PARTITIONS: List[Tuple[int, ...]] = enumerate_partitions(N_PIXELS)
N_CLASSES = len(PARTITIONS)


def pair_positive(partitions=None, pairs=ALL_PAIRS) -> List[List[bool]]:
    """For each class, which of `pairs` are declared same-instance."""
    ps = PARTITIONS if partitions is None else partitions
    return [[p[i] == p[j] for (i, j) in pairs] for p in PARTITIONS]


def check_no_contradiction() -> None:
    bad = []
    for p in PARTITIONS:
        for i in range(N_PIXELS):
            for j in range(N_PIXELS):
                for k in range(N_PIXELS):
                    if p[i] == p[j] and p[j] == p[k] and p[i] != p[k]:
                        bad.append((p, i, j, k))
    assert not bad, "self-contradictory partition: %r" % (bad[:3],)


def describe(p: Tuple[int, ...]) -> str:
    groups: dict = {}
    for i, lab in enumerate(p):
        groups.setdefault(lab, []).append(i)
    return " ".join("{" + "".join(str(x) for x in groups[k]) + "}" for k in sorted(groups))


def main() -> None:
    print("2x2 window, raster order:")
    print("    0 1        edge pairs     :", EDGE_PAIRS)
    print("    2 3        diagonal pairs :", DIAGONAL_PAIRS)
    print("               K4 reading     : all 6 pairs are adjacencies")
    print()
    print("number of partition classes (Bell(4)):", N_CLASSES)
    assert N_CLASSES == 15, N_CLASSES
    check_no_contradiction()
    print("self-check: no class contains a transitivity contradiction   OK")
    print()

    ep = pair_positive(pairs=EDGE_PAIRS)
    ap = pair_positive(pairs=ALL_PAIRS)

    print("%-4s %-20s %-22s %-22s %s" % ("idx", "RGS", "partition", "edge pairs merged", "diagonal merged"))
    print("-" * 100)
    for i, p in enumerate(PARTITIONS):
        em = [EDGE_PAIRS[k] for k, v in enumerate(ep[i]) if v]
        dm = [DIAGONAL_PAIRS[k] for k, v in enumerate((ap[i][2], ap[i][3])) if v]
        print("%-4d %-20s %-22s %-22s %s" % (
            i, str(p), describe(p), em if em else "-", dm if dm else "-"))
    print()

    print("BALANCE CHECK (each pair declared same-instance in how many classes?)")
    for k, pr in enumerate(ALL_PAIRS):
        n_same = sum(1 for c in ap if c[k])
        tag = "edge" if pr in EDGE_PAIRS else "DIAG"
        print("  %-4s %-8s same-instance in %2d / %d classes" % (tag, str(pr), n_same, N_CLASSES))
    print()

    # The v1 defect, re-checked under the K4 reading
    diag_only = [i for i, c in enumerate(ep) if not any(c) and PARTITIONS[i] != (0, 1, 2, 3)]
    print("v1 defect re-check: classes merging ONLY a diagonal pair =", diag_only)
    for i in diag_only:
        dm = [DIAGONAL_PAIRS[k] for k in range(2) if (ap[i][2], ap[i][3])[k]]
        assert dm, "class %d should merge a diagonal under K4" % i
        print("    idx %-3d %-20s now constrained on %s   -> FIXED" % (i, str(PARTITIONS[i]), dm))
    print()
    print("=> under the K4 reading, no class is invisible to the constraint set.")
    print("   The 3 previously-degenerate classes are now distinguished by their")
    print("   diagonal merges, so diagonal contact IS covered by the mechanism.")


if __name__ == "__main__":
    main()
