"""Corrected CellBinDB evaluator -- an independent, instance-identity-preserving
reference implementation.

WHY THIS EXISTS
---------------
The official evaluator (`cs-benchmark/src/eval/cell_eval_multi.py`, pinned commit
4f7e50fbfbeeb6b9169c3040419b7da63d6a0004) does the following, verified by reading
its source:

    arr_ = np.zeros(self._suitable_shape, dtype=np.uint8)   # <- uint8 buffer
    arr  = tifffile.imread(image_path, key=0)               # <- may be uint16
    arr_[:h, :w] = arr                                      # <- silent truncation
    arr_ = label(arr_, connectivity=2)                      # <- 8-conn relabel

    (a) it reads only the first page (`key=0`);
    (b) it copies into a uint8 buffer, so any label value > 255 is truncated
        (value mod 256) with no warning or error;
    (c) it then RE-DERIVES objects as 8-connected components of the (binary)
        result, which discards whatever instance identity the label values
        carried and can merge diagonally touching distinct instances;
    (d) it never reads `-instancemask.tif` at all.

Consequences for measurement are quantified by `instance_audit.py`. This module
implements the alternative:

    * instance labels are read as int32/int64 and NEVER round-tripped through
      uint8; a uint8 input carrying instance labels is rejected, not converted;
    * no connectivity-based relabelling -- instance identity is taken from the
      label values themselves;
    * per-image streaming (no whole-cohort array materialisation);
    * the same metric definitions as the paper uses, so numbers stay comparable
      in *definition* even though they are not comparable in *value* to the
      originally published table (the ground-truth representation differs).

INTENTIONAL DIVERGENCE FROM UPSTREAM (documented so it can be disclosed)
-----------------------------------------------------------------------
Upstream classifies merge/split via a graph over the *modified* IoU matrix
(`_get_modified_iou` bumps small low-IoU overlaps to `cutoff2` so that a
swallowed small object is not misreported as a miss). This module uses a simpler,
explicit rule instead (see `object_stats`). The two agree on unambiguous cases
and can differ on tiny-object cases. That difference is a *design choice we
disclose*, not a bug we found.

Metric definitions (matched to upstream `metrics.py`, verified by reading it):
  * precision / recall / f1 / dice are PIXEL-level foreground statistics
    (NOT object-level), computed over the whole image;
  * SQ / RQ / PQ use an IoU threshold of 0.5;
  * PQ = SQ * RQ;
  * aggregation here is image-macro, matching upstream's `.mean()`.

Licence note: upstream `metrics.py` is a DeepCell derivative under a modified
Apache-2.0 licence restricted to non-commercial academic use. This file is an
independent implementation written from the metric definitions and contains no
upstream code, so it carries no such restriction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment

__all__ = [
    "LabelDtypeError",
    "load_instance_labels",
    "pixel_stats",
    "object_stats",
    "ObjectStats",
    "macro_average",
    "PQ_IOU_THRESHOLD",
    "DEFAULT_CUTOFF1",
]

# PQ / SQ / RQ matching threshold (upstream `compute_pq(iou_threshold=0.5)`).
PQ_IOU_THRESHOLD = 0.5
# Upstream default passed by cell_eval_multi.py. In DeepCell's cost matrix this is
# the *unmatched* cost, so accepting a match requires IoU > 1 - cutoff1 == 0.45.
DEFAULT_CUTOFF1 = 0.55


class LabelDtypeError(ValueError):
    """Raised when an array cannot safely carry instance label values."""


def load_instance_labels(path: str, *, allow_uint8: bool = False) -> np.ndarray:
    """Load an instance label image as int32, refusing lossy representations.

    A uint8 array is almost always a *semantic* (binary) mask being passed where
    an instance mask is expected. It is allowed only with `allow_uint8=True`, and
    is then treated as ONE foreground object -- never as 255 objects.
    """
    a = tifffile.imread(path)
    if a.ndim != 2:
        raise ValueError("expected a 2D label image, got shape %s" % (a.shape,))
    if a.dtype == np.uint8:
        if not allow_uint8:
            raise LabelDtypeError(
                "%s is uint8. Instance labels must not be stored in 8 bits: upstream does "
                "exactly that and silently truncates labels > 255. If this is a semantic "
                "(binary) mask, pass allow_uint8=True and note it carries no instance "
                "identity." % os.path.basename(path)
            )
        return (a > 0).astype(np.int32)
    if not np.issubdtype(a.dtype, np.integer):
        raise LabelDtypeError("non-integer label dtype %s" % a.dtype)
    return a.astype(np.int32, copy=False)


def _check_same_shape(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if y_true.shape != y_pred.shape:
        raise ValueError("shape mismatch: gt %s vs pred %s" % (y_true.shape, y_pred.shape))


def pixel_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    """Pixel-level foreground statistics (same definitions as upstream).

    Undefined quantities are returned as None rather than NaN so callers cannot
    silently average them away.
    """
    _check_same_shape(y_true, y_pred)
    t = y_true > 0
    p = y_pred > 0
    inter = int(np.count_nonzero(t & p))
    n_t = int(np.count_nonzero(t))
    n_p = int(np.count_nonzero(p))
    union = int(np.count_nonzero(t | p))

    if n_t:
        recall: Optional[float] = inter / n_t
    else:
        recall = None
    if n_p:
        precision: Optional[float] = inter / n_p
    elif n_t:
        precision = 0.0          # upstream: ZeroDivisionError -> 0
    else:
        precision = None
    if recall is None or precision is None:
        f1: Optional[float] = None
    elif recall + precision == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    # upstream: dice returns 1.0 when both arrays are empty (with a warning)
    dice = 1.0 if (n_t + n_p) == 0 else 2.0 * inter / (n_t + n_p)
    iou = inter / union if union else None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice": dice,
        "iou": iou,
        "n_true_px": n_t,
        "n_pred_px": n_p,
        "n_inter_px": inter,
    }


def _nonzero_labels(a: np.ndarray) -> np.ndarray:
    if not np.any(a):
        return np.array([], dtype=np.int32)
    return np.unique(a[a > 0]).astype(np.int32)


def _iou_matrix(y_true: np.ndarray, y_pred: np.ndarray, t_lab: np.ndarray, p_lab: np.ndarray) -> np.ndarray:
    """IoU between every GT object and every predicted object.

    Computed from the joint histogram of (gt, pred) label pairs -- O(pixels).
    Upstream instead does O(n_true * n_pred) full-image comparisons, which is the
    dominant cost of the official evaluator.
    """
    if t_lab.size == 0 or p_lab.size == 0:
        return np.zeros((t_lab.size, p_lab.size), dtype=np.float64)

    t_index = {int(v): i for i, v in enumerate(t_lab)}
    p_index = {int(v): j for j, v in enumerate(p_lab)}

    inter = np.zeros((t_lab.size, p_lab.size), dtype=np.float64)
    both = (y_true > 0) & (y_pred > 0)
    if np.any(both):
        pairs = np.stack([y_true[both].ravel(), y_pred[both].ravel()], axis=1)
        uniq, counts = np.unique(pairs, axis=0, return_counts=True)
        for (a, b), c in zip(uniq.tolist(), counts.tolist()):
            i = t_index.get(int(a))
            j = p_index.get(int(b))
            if i is not None and j is not None:
                inter[i, j] = c

    area_t = np.array([int(np.count_nonzero(y_true == v)) for v in t_lab], dtype=np.float64)
    area_p = np.array([int(np.count_nonzero(y_pred == v)) for v in p_lab], dtype=np.float64)
    union = area_t[:, None] + area_p[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


@dataclass
class ObjectStats:
    n_true: int = 0
    n_pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    sq: float = 0.0
    rq: float = 0.0
    pq: float = 0.0
    # merge: one predicted object overlaps >= 2 GT objects
    merge_events: int = 0
    # split: one GT object is overlapped by >= 2 predicted objects
    split_events: int = 0
    fn_from_merge: int = 0   # GT objects lost inside merge events
    fp_from_split: int = 0   # extra predicted objects created by split events
    # how many pairs survived the assignment rule (IoU > 1 - cutoff1)
    n_assigned: int = 0
    mean_assigned_iou: Optional[float] = None
    matched_gt_labels: List[int] = field(default_factory=list)
    matched_pred_labels: List[int] = field(default_factory=list)


def object_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    cutoff1: float = DEFAULT_CUTOFF1,
    iou_threshold: float = PQ_IOU_THRESHOLD,
) -> ObjectStats:
    """Object-level matching, SQ/RQ/PQ, and merge/split event counts.

    Matching: Hungarian assignment maximising total IoU; a pair is *accepted*
    only if IoU > 1 - cutoff1, which reproduces upstream's threshold semantics
    (`cutoff1` is the cost of leaving an object unmatched). TP for PQ/SQ/RQ then
    requires IoU >= iou_threshold, following the standard PQ convention.
    """
    _check_same_shape(y_true, y_pred)
    t_lab = _nonzero_labels(y_true)
    p_lab = _nonzero_labels(y_pred)

    st = ObjectStats(n_true=int(t_lab.size), n_pred=int(p_lab.size))
    if st.n_true == 0 and st.n_pred == 0:
        return st

    iou = _iou_matrix(y_true, y_pred, t_lab, p_lab)
    accept = 1.0 - cutoff1

    if t_lab.size and p_lab.size:
        ri, ci = linear_sum_assignment(-iou)

        accepted = [(int(i), int(j)) for i, j in zip(ri, ci) if iou[i, j] > accept]
        st.n_assigned = len(accepted)
        if accepted:
            vals = [float(iou[i, j]) for i, j in accepted]
            st.mean_assigned_iou = float(np.mean(vals))
            st.matched_gt_labels = [int(t_lab[i]) for i, _ in accepted]
            st.matched_pred_labels = [int(p_lab[j]) for _, j in accepted]

        tp_pairs = [(i, j) for i, j in zip(ri, ci) if iou[i, j] >= iou_threshold]
        st.tp = len(tp_pairs)
        st.sq = float(np.mean([iou[i, j] for i, j in tp_pairs])) if tp_pairs else 0.0

        over_t = (iou > 0).sum(axis=1)   # per GT: number of overlapping predictions
        over_p = (iou > 0).sum(axis=0)   # per prediction: number of overlapping GT
        st.split_events = int(np.count_nonzero(over_t >= 2))
        st.merge_events = int(np.count_nonzero(over_p >= 2))
        st.fp_from_split = int(np.sum(np.maximum(over_t[over_t >= 2] - 1, 0)))
        st.fn_from_merge = int(np.sum(np.maximum(over_p[over_p >= 2] - 1, 0)))

    st.fn = st.n_true - st.tp
    st.fp = st.n_pred - st.tp
    denom = st.tp + 0.5 * st.fp + 0.5 * st.fn
    st.rq = (st.tp / denom) if denom > 0 else 0.0
    st.pq = st.sq * st.rq
    return st


def macro_average(rows: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    """Image-macro mean over per-image dicts, ignoring undefined (None) entries.

    Also reports how many images contributed to each metric (`<key>__n`), because
    silently dropping undefined entries is exactly how an empty-GT image can
    inflate a reported mean.
    """
    keys: set = set()
    for r in rows:
        keys.update(r.keys())
    out: Dict[str, Optional[float]] = {}
    for k in sorted(keys):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
        vals = [v for v in vals if v is not None]
        out[k] = float(np.mean(vals)) if vals else None
        out[k + "__n"] = len(vals)
    return out
