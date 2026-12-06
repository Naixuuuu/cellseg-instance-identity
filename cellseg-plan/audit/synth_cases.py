"""Synthetic unit tests for the corrected evaluator and for the official
loader's failure modes.

EVERY ARRAY HERE IS SYNTHETIC. None of it is experimental data. The point is to
pin down failure modes with hand-checkable expected values, not to measure
performance.

Run:  python synth_cases.py
Exit code 0 = all cases behaved as expected.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import tifffile

import corrected_eval as ce

FAILS = []
PASSES = []


def check(name: str, got, want, tol: float = 1e-9):
    ok = False
    if isinstance(want, float) and isinstance(got, (int, float, np.floating)):
        ok = abs(float(got) - want) <= tol
    else:
        ok = got == want
    (PASSES if ok else FAILS).append(name)
    print("  [%s] %-52s got=%s want=%s" % ("OK " if ok else "FAIL", name, got, want))


def official_load(a: np.ndarray, suitable_shape=None, as_binary: bool = True) -> np.ndarray:
    """Faithful reimplementation of cell_eval_multi.py::_load_image.

    `as_binary=True` reproduces the realistic path: what the official evaluator is
    actually given as GT is the `-mask.tif` SEMANTIC mask, which is binary (0/255).
    Passing instance labels instead (as_binary=False) shows that skimage's
    `label()` conserves distinct input values, so diagonal contacts are NOT merged
    in that case -- an important scoping detail.

    Kept here (not imported) so the audit does not depend on the upstream repo at
    runtime; see AUDIT_REPORT.md for the pinned commit.
    """
    from skimage.measure import label

    src = (a > 0).astype(np.uint8) * 255 if as_binary else a
    if suitable_shape is None:
        suitable_shape = a.shape
    arr_ = np.zeros(suitable_shape, dtype=np.uint8)      # <-- the uint8 buffer
    h, w = a.shape
    arr_[:h, :w] = src                                   # <-- silent truncation
    return label(arr_, connectivity=2)


def case(name):
    print("\n=== %s" % name)


# ---------------------------------------------------------------- 1. >255 labels
case("1. label values > 255 (300 objects)")
n = 300
a = np.zeros((40, 40), dtype=np.int32)
# place 300 single-pixel objects on a coarse grid so no two touch
coords = [(r, c) for r in range(0, 40, 2) for c in range(0, 40, 2)][:n]
for k, (r, c) in enumerate(coords, start=1):
    a[r, c] = k
n_true = int(np.unique(a[a > 0]).size)
check("int32 keeps all 300 distinct label values", n_true, n)
trunc = (a % 256).astype(np.uint8)
n_trunc = int(np.unique(trunc[trunc > 0]).size) if np.any(trunc) else 0
print("      official uint8 copy -> distinct nonzero values: %d (was %d)" % (n_trunc, n_true))
check("uint8 truncation loses label identity (collision)", n_trunc < n_true, True)
loaded = ce.load_instance_labels  # noqa: F841  (existence check only)
o = official_load(a)
n_official = int(np.unique(o[o > 0]).size)
print("      official loader -> objects: %d (true instances: %d)" % (n_official, n_true))
print("      NOTE: fed the BINARY semantic mask the official pipeline does not even")
print("      see the 300 label values -- it sees one foreground blob per connected")
print("      group. The uint8 truncation is a latent defect that only fires if")
print("      instance labels are passed down this path. Both are reported.")
check("uint8 copy loses label identity", n_trunc < n_true, True)
check("truncation creates label collisions (fewer unique values)", n_true - n_trunc > 0, True)

# ------------------------------------------------- 2. diagonal contact
case("2. two distinct instances touching only diagonally")
b = np.zeros((8, 8), dtype=np.int32)
b[2, 2] = 1
b[3, 3] = 2
check("GT has 2 instances", int(np.unique(b[b > 0]).size), 2)
st = ce.object_stats(b, b)
check("corrected eval: perfect match TP=2", st.tp, 2)
check("corrected eval: PQ=1", st.pq, 1.0, 1e-9)
from scipy import ndimage as ndi

cc4 = ndi.label(b > 0, structure=ndi.generate_binary_structure(2, 1))[1]
cc8 = ndi.label(b > 0, structure=ndi.generate_binary_structure(2, 2))[1]
check("4-connectivity sees 2 components", int(cc4), 2)
check("8-connectivity merges them into 1", int(cc8), 1)
o = official_load(b)
check("official loader reports 1 object (merged)", int(np.unique(o[o > 0]).size), 1)
print("      NOTE: official_load() is fed the BINARY semantic mask (as the official")
print("      evaluator is), so diagonal contact collapses. With INSTANCE labels as")
print("      input, skimage's label() preserves distinct values instead -- see case 15.")

# ------------------------------------------------- 3. fragmented instance
case("3. one instance as two disconnected fragments")
c = np.zeros((10, 10), dtype=np.int32)
c[1, 1] = 7
c[7, 7] = 7
check("GT has 1 instance (one label)", int(np.unique(c[c > 0]).size), 1)
st = ce.object_stats(c, c)
check("corrected eval: n_true=1, TP=1", (st.n_true, st.tp), (1, 1))
o = official_load(c)
check("official loader reports 2 objects (fragmented)", int(np.unique(o[o > 0]).size), 2)

# ------------------------------------------------- 4/5/6. empty cases
case("4. empty GT, non-empty prediction")
e = np.zeros((6, 6), dtype=np.int32)
p = np.zeros((6, 6), dtype=np.int32)
p[1:4, 1:4] = 1
ps = ce.pixel_stats(e, p)
check("recall undefined when GT empty (None)", ps["recall"], None)
check("precision defined = 0.0", ps["precision"], 0.0)
os_ = ce.object_stats(e, p)
check("object stats: n_true=0, n_pred=1, tp=0, pq=0", (os_.n_true, os_.n_pred, os_.tp, os_.pq), (0, 1, 0, 0.0))

case("5. non-empty GT, empty prediction")
ps = ce.pixel_stats(p, e)
check("precision undefined-safe = 0.0 when pred empty", ps["precision"], 0.0)
check("recall = 0.0", ps["recall"], 0.0)
os_ = ce.object_stats(p, e)
check("object stats: tp=0, fn=1, pq=0", (os_.tp, os_.fn, os_.pq), (0, 1, 0.0))

case("6. both empty")
ps = ce.pixel_stats(e, e)
check("dice = 1.0 by upstream convention (documented)", ps["dice"], 1.0)
check("iou undefined (None)", ps["iou"], None)
os_ = ce.object_stats(e, e)
check("object stats all zero", (os_.n_true, os_.n_pred, os_.tp, os_.pq), (0, 0, 0, 0.0))

# ------------------------------------------------- 7. perfect match
case("7. perfect match, 3 objects")
g = np.zeros((20, 20), dtype=np.int32)
g[2:6, 2:6] = 1
g[10:16, 2:8] = 2
g[2:8, 12:18] = 3
st = ce.object_stats(g, g)
check("TP=3, FP=0, FN=0", (st.tp, st.fp, st.fn), (3, 0, 0))
check("PQ=SQ=RQ=1", (st.pq, st.sq, st.rq), (1.0, 1.0, 1.0))
check("no merge/split events", (st.merge_events, st.split_events), (0, 0))

# ------------------------------------------------- 8. merge (2 GT -> 1 pred)
case("8. merge: two GT objects predicted as one")
pred = np.zeros_like(g)
pred[2:6, 2:6] = 1
pred[10:16, 2:8] = 2
pred[2:8, 12:18] = 3
pred[2:16, 2:8] = 1          # union of GT 1 and GT 2 as a single prediction
st = ce.object_stats(g, pred)
check("merge_events = 1", st.merge_events, 1)
check("fn_from_merge >= 1", st.fn_from_merge >= 1, True)
check("TP = 1 (only the untouched object matches at IoU>=0.5)", st.tp, 1)
check("RQ < 1", st.rq < 1.0, True)

# ------------------------------------------------- 9. split (1 GT -> 2 pred)
case("9. split: one GT object predicted as an UNEVEN 3:1 split")
g2 = np.zeros((16, 16), dtype=np.int32)
g2[2:14, 2:14] = 1                     # 12x12 = 144 px
p2 = np.zeros_like(g2)
p2[2:14, 2:5] = 1                      # 12x3 = 36 px  -> IoU 36/144 = 0.25
p2[2:14, 5:14] = 2                     # 12x9 = 108 px -> IoU 108/144 = 0.75
st = ce.object_stats(g2, p2)
check("split_events = 1", st.split_events, 1)
check("fp_from_split = 1", st.fp_from_split, 1)
check("TP = 1 (the large piece clears IoU>=0.5)", st.tp, 1)
check("RQ = 1/1.5 = 0.6667", st.rq, 2.0 / 3.0, 1e-9)
check("PQ = SQ*RQ < RQ", st.pq < st.rq, True)

# ---------------------------------------- 9b. the exact-0.50 knife edge
case("9b. an EVEN 50:50 split puts every piece at IoU exactly 0.50")
g2b = np.zeros((16, 16), dtype=np.int32)
g2b[4:16, 4:16] = 1                    # 12x12 = 144 px
p2b = np.zeros_like(g2b)
p2b[4:16, 4:10] = 1                    # 12x6 = 72 px -> IoU exactly 72/144 = 0.50
p2b[4:16, 10:16] = 2                   # 12x6 = 72 px -> IoU exactly 0.50
st = ce.object_stats(g2b, p2b)
check("split_events = 1 (detected)", st.split_events, 1)
check("but TP = 1: IoU==0.50 counts as a match", st.tp, 1)
check("SQ = 0.5", st.sq, 0.5, 1e-9)
check("PQ = 0.3333 despite a genuine split", st.pq, 1.0 / 3.0, 1e-9)
print("      NOTE: an even split sits exactly ON the IoU>=0.5 boundary. PQ therefore")
print("      rewards a half-split. Report IoU-threshold sensitivity (0.5 vs 0.5+eps).")

# ------------------------------------------------- 10. edge truncation
case("10. object truncated by the image border")
g3 = np.zeros((16, 16), dtype=np.int32)
g3[0:4, 0:4] = 1        # touches the corner
g3[8:12, 8:12] = 2
st = ce.object_stats(g3, g3)
check("border object still counted and matched", (st.n_true, st.tp), (2, 2))
check("no padding artefact (PQ=1)", st.pq, 1.0)

# ------------------------------------------------- 11. non-contiguous labels
case("11. non-contiguous labels {2,5,60} (real CellBinDB starts at 2)")
g4 = np.zeros((20, 20), dtype=np.int32)
g4[1:4, 1:4] = 2
g4[6:10, 6:10] = 5
g4[12:18, 12:18] = 60
check("3 objects despite gaps in label values", int(np.unique(g4[g4 > 0]).size), 3)
st = ce.object_stats(g4, g4)
check("perfect match on non-contiguous labels", (st.tp, st.pq), (3, 1.0))

# ------------------------------------------------- 12. shared interface
case("12a. two instances sharing an EDGE (4-connected contact)")
g5 = np.zeros((10, 10), dtype=np.int32)
g5[2:8, 2:5] = 1
g5[2:8, 5:8] = 2
check("GT has 2 instances", int(np.unique(g5[g5 > 0]).size), 2)
st = ce.object_stats(g5, g5)
check("corrected eval: perfect match across the interface", (st.tp, st.pq), (2, 1.0))
o = official_load(g5)
check("official loader COLLAPSES edge-touching instances into 1 object",
      int(np.unique(o[o > 0]).size), 1)
print("      -> edge contact is the DOMINANT case: any two instances that share a")
print("         pixel edge become one object, under both 4- and 8-connectivity.")

case("12b. two instances touching only DIAGONALLY")
g5b = np.zeros((10, 10), dtype=np.int32)
g5b[2:5, 2:5] = 1
g5b[5:8, 5:8] = 2
check("GT has 2 instances", int(np.unique(g5b[g5b > 0]).size), 2)
st = ce.object_stats(g5b, g5b)
check("corrected eval: perfect match", (st.tp, st.pq), (2, 1.0))
o = official_load(g5b)
check("official loader MERGES them into 1 object", int(np.unique(o[o > 0]).size), 1)
print("      -> this is the mechanism by which the official pipeline can destroy")
print("         instance identity even when all label values are in range.")

# ------------------------------------------------- 15. scope of the merge effect
case("15. scope: which contact geometry does the official pipeline actually merge?")
edge = np.zeros((10, 10), dtype=np.int32)
edge[2:8, 2:5] = 1
edge[2:8, 5:8] = 2
diag = np.zeros((10, 10), dtype=np.int32)
diag[2:5, 2:5] = 1
diag[5:8, 5:8] = 2
for nm, arr in (("edge-touching", edge), ("diagonal-touching", diag)):
    n_true = int(np.unique(arr[arr > 0]).size)
    o_bin = official_load(arr)
    o_inst = official_load(arr, as_binary=False)
    cb = int(np.unique(o_bin[o_bin > 0]).size)
    ci = int(np.unique(o_inst[o_inst > 0]).size)
    print("      %-18s instances=%d | official(binary GT)=%d | official(instance GT)=%d"
          % (nm, n_true, cb, ci))
check("edge contact merges on binary GT (4- and 8-conn agree)",
      int(np.unique(official_load(edge)[official_load(edge) > 0]).size), 1)
check("diagonal contact merges on binary GT",
      int(np.unique(official_load(diag)[official_load(diag) > 0]).size), 1)
o_inst_diag = official_load(diag, as_binary=False)
check("with INSTANCE labels, no merge happens (skimage keeps values)",
      int(np.unique(o_inst_diag[o_inst_diag > 0]).size), 2)

# ------------------------------------------------- 13. tiny swallowed object
case("13. tiny object fully contained in a larger prediction")
g6 = np.zeros((20, 20), dtype=np.int32)
g6[2:18, 2:18] = 1
g6[8:10, 8:10] = 2          # 4-pixel object inside
p6 = np.zeros_like(g6)
p6[2:18, 2:18] = 1
st = ce.object_stats(g6, p6)
check("tiny GT object is not matched (TP=1)", st.tp, 1)
check("fn = 1", st.fn, 1)
check("merge_events >= 1 (pred 1 overlaps 2 GT)", st.merge_events >= 1, True)

# ------------------------------------------------- 14. dtype guard
case("14. uint8 instance labels are refused, not converted")
with tempfile.TemporaryDirectory() as d:
    p8 = os.path.join(d, "u8.tif")
    tifffile.imwrite(p8, (g > 0).astype(np.uint8) * 255)
    try:
        ce.load_instance_labels(p8)
        check("uint8 rejected without allow_uint8", "no error", "LabelDtypeError")
    except ce.LabelDtypeError:
        check("uint8 rejected without allow_uint8", "LabelDtypeError", "LabelDtypeError")
    v = ce.load_instance_labels(p8, allow_uint8=True)
    check("allow_uint8=True -> single foreground object", int(np.unique(v[v > 0]).size), 1)

    p16 = os.path.join(d, "u16.tif")
    tifffile.imwrite(p16, g.astype(np.uint16))
    v16 = ce.load_instance_labels(p16)
    check("uint16 instance mask loads and keeps 3 objects", int(np.unique(v16[v16 > 0]).size), 3)
    check("loaded dtype is int32", str(v16.dtype), "int32")

# ---------------------------------------------------------------- summary
print("\n" + "=" * 72)
print("PASSED %d / %d" % (len(PASSES), len(PASSES) + len(FAILS)))
if FAILS:
    print("FAILED:")
    for f in FAILS:
        print("   -", f)
print("=" * 72)
sys.exit(1 if FAILS else 0)
