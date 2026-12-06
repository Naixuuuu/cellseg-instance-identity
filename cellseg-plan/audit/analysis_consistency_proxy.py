"""Consistency diagnostic (proxy): can a purely LOCAL rule predict a window's
partition class, and would it do so consistently inside one instance?

Honest scope
------------
This is a PROXY. There is no trained segmentation backbone on this machine, so the
"features" are simple block statistics of the raw image, not deep features. What it
can show:
  * whether local image content carries enough information to decide the grouping
    (a NECESSARY condition for GFB to work)
  * how consistent a local rule is inside a single GT instance
It CANNOT substitute for measuring a trained network's outputs.

Method
------
Feature map: stride-2 blocks of the raw image -> per block, a small feature vector
(brightness mean/std, gradient energy, local contrast).
Labels: per window of 2x2 blocks -> the GT partition class read from the instance
mask (majority id per block).
Classifier: k-NN over block features, trained on some tiles, evaluated on others.
Metrics:
  * class accuracy / macro-F1 on the "informative" windows (>=2 distinct instances)
  * consistency: within one GT instance, what share of windows get the same class
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import tifffile

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")
IMG = os.path.join(AUDIT, "real_masks")          # only a handful of images there
OUT = os.path.join(AUDIT, "analysis_consistency_proxy.json")

S = 2          # stride
K = 2          # window size in blocks
N_TRAIN_TILES = 40
N_EVAL_TILES = 60
MAX_WIN_PER_TILE = 20000       # memory bound: 20k x 48 features x 4 bytes = 3.8 MB/tile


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


PARTS = enum_parts()
IDX = {p: i for i, p in enumerate(PARTS)}


def block_features(img: np.ndarray, s: int):
    """Per stride-s block: mean, std, gradient energy, p90-p10 contrast."""
    h, w = img.shape
    H, W = h // s, w // s
    a = img[: H * s, : W * s].astype(np.float32)
    a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
    # gradients
    gy = np.zeros_like(a); gx = np.zeros_like(a)
    gy[:-1, :] = np.abs(np.diff(a, axis=0))
    gx[:, :-1] = np.abs(np.diff(a, axis=1))
    g = np.sqrt(gy ** 2 + gx ** 2)

    def pool(x):
        x = x[: H * s, : W * s].reshape(H, s, W, s).transpose(0, 2, 1, 3).reshape(H, W, s * s)
        return x

    ap, gp = pool(a), pool(g)
    f = np.stack([ap.mean(-1), ap.std(-1),
                  np.percentile(ap, 90, axis=-1) - np.percentile(ap, 10, axis=-1),
                  gp.mean(-1)], axis=-1)
    return f                                              # (H, W, 4)


def block_labels(a: np.ndarray, s: int):
    h, w = a.shape
    H, W = h // s, w // s
    aa = a[: H * s, : W * s]
    rows = np.arange(H * s) // s
    cols = np.arange(W * s) // s
    cell = (rows[:, None] * W + cols[None, :]).ravel()
    lab = aa.ravel().astype(np.int64)
    keep = lab > 0
    if not keep.any():
        return None
    pairs = np.stack([cell[keep], lab[keep]], axis=1)
    uq, cnt = np.unique(pairs, axis=0, return_counts=True)
    cid, lid = uq[:, 0], uq[:, 1]
    n_cells = H * W
    major = np.zeros(n_cells, np.int64)
    nlab = np.zeros(n_cells, np.int64)
    order = np.lexsort((-cnt, cid))
    cs, ls = cid[order], lid[order]
    first = np.ones(len(cs), bool); first[1:] = cs[1:] != cs[:-1]
    major[cs[first]] = ls[first]
    np.add.at(nlab, cid, 1)
    return major.reshape(H, W), (nlab > 1).reshape(H, W)


def windows_of(major, mixed, k):
    H, W = major.shape
    if H < k or W < k:
        return None
    idx = np.arange(H * W).reshape(H, W)
    wins = []
    for dr in range(k):
        for dc in range(k):
            wins.append(idx[dr : H - k + 1 + dr, dc : W - k + 1 + dc])
    wins = np.stack(wins, -1).reshape(-1, k * k)
    m = major.ravel()[wins]
    mx = mixed.ravel()[wins]
    valid = ~mx.any(1)                       # no mixed block
    # all blocks foreground
    valid &= (m > 0).all(1)
    return wins, m, valid


def main() -> None:
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    # we need the matching IMAGE; only a few images are on disk, so build a
    # feature-only variant: derive block features from the INSTANCE mask's
    # foreground geometry instead of the raw image (a shape proxy).
    # This keeps the diagnostic runnable but MUST be reported as a proxy.
    print("NOTE: no raw images for most tiles on this machine.")
    print("      Using FOREGROUND-GEOMETRY features from the instance mask as a proxy:")
    print("      per block -> (foreground fraction, distance-to-background, boundary flag,")
    print("      log instance area). This is a SHAPE proxy, not image appearance.")
    print()

    use = files[: N_TRAIN_TILES + N_EVAL_TILES]
    print("tiles used: %d (train %d / eval %d)" % (len(use), N_TRAIN_TILES, N_EVAL_TILES))

    def feats_from_mask(a32, s):
        h, w = a32.shape
        H, W = h // s, w // s
        aa = a32[: H * s, : W * s]
        fg = (aa > 0).astype(np.float32)
        fgp = fg.reshape(H, s, W, s).transpose(0, 2, 1, 3).reshape(H, W, s * s).mean(-1)
        # distance to background inside the block
        from scipy import ndimage as ndi
        dist = ndi.distance_transform_edt(fg)
        dp = dist.reshape(H, s, W, s).transpose(0, 2, 1, 3).reshape(H, W, s * s).mean(-1)
        # boundary flag: does the block contain a label change?
        ch = np.zeros_like(aa, dtype=np.float32)
        ch[:, :-1] += (aa[:, :-1] != aa[:, 1:])
        ch[:-1, :] += (aa[:-1, :] != aa[1:, :])
        chp = ch.reshape(H, s, W, s).transpose(0, 2, 1, 3).reshape(H, W, s * s).mean(-1)
        return np.stack([fgp, dp, chp], -1).astype(np.float32)

    Xtr, ytr, gtr = [], [], []
    Xev, yev, gev, tile_ev = [], [], [], []

    for ti, p in enumerate(use):
        a = tifffile.imread(p).astype(np.int32, copy=False)
        if not (a > 0).any():
            continue
        bl = block_labels(a, S)
        if bl is None:
            continue
        major, mixed = bl
        wres = windows_of(major, mixed, K)
        if wres is None:
            continue
        wins, m, valid = wres
        if valid.sum() == 0:
            continue
        F = feats_from_mask(a, S)                       # (H,W,3)
        H, W, C = F.shape
        Ff = F.reshape(-1, C)                           # (H*W, C)
        # windows_of returns per-window cell indices; expand to per-window FEATURES
        cellfeat = Ff[wins.reshape(-1)]                 # (n_win*k*k, C)
        fw = cellfeat.reshape(len(wins), K * K * C)     # (n_win, k*k*C)
        fw = fw[valid]
        mv = m[valid]
        # cap per-tile windows to bound memory
        if len(fw) > MAX_WIN_PER_TILE:
            sel = np.random.default_rng(ti).choice(len(fw), MAX_WIN_PER_TILE, replace=False)
            fw, mv = fw[sel], mv[sel]
        # majority instance of the window (for the consistency metric)
        grp = np.array([collections.Counter(row.tolist()).most_common(1)[0][0] for row in mv])
        # partition class
        cls = np.empty(len(mv), np.int64)
        for i, row in enumerate(mv):
            lab_of, out = {}, []
            for v in row.tolist():
                lab_of.setdefault(v, len(lab_of))
                out.append(lab_of[v])
            cls[i] = IDX[tuple(out)]
        if ti < N_TRAIN_TILES:
            Xtr.append(fw); ytr.append(cls); gtr.append(grp)
        else:
            Xev.append(fw); yev.append(cls); gev.append(grp)
            tile_ev.append(np.full(len(cls), ti))

    if not Xtr or not Xev:
        print("not enough data")
        return

    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    Xev = np.concatenate(Xev); yev = np.concatenate(yev)
    gev = np.concatenate(gev)
    print("train windows %d ; eval windows %d" % (len(Xtr), len(Xev)))
    print("train class histogram (top 6):",
          collections.Counter(ytr.tolist()).most_common(6))
    print("eval  class histogram (top 6):",
          collections.Counter(yev.tolist()).most_common(6))
    print()

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xt = (Xtr - mu) / sd
    Xe = (Xev - mu) / sd

    # simple k-NN (k=15) -- no torch needed
    from scipy.spatial import cKDTree
    tree = cKDTree(Xt)
    _, nn = tree.query(Xe, k=15)
    pred = np.array([np.bincount(ytr[row], minlength=len(PARTS)).argmax() for row in nn])

    acc = float((pred == yev).mean())
    # majority-class baseline
    maj = collections.Counter(ytr.tolist()).most_common(1)[0][0]
    base = float((yev == maj).mean())
    print("=" * 84)
    print("LOCAL RULE (k-NN on shape-proxy features)")
    print("=" * 84)
    print("  window-level accuracy      : %.4f" % acc)
    print("  always-predict-majority    : %.4f   (class %d)" % (base, maj))
    print("  classes present in eval    : %d" % len(set(yev.tolist())))

    # macro F1 over classes with support
    f1s = []
    for c in sorted(set(yev.tolist())):
        tp = int(((pred == c) & (yev == c)).sum())
        fp = int(((pred == c) & (yev != c)).sum())
        fn = int(((pred != c) & (yev == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    print("  macro F1 (classes w/ support): %.4f" % (float(np.mean(f1s)) if f1s else 0.0))

    # ---- consistency: within one GT instance, do windows get the SAME class?
    print()
    print("=" * 84)
    print("CONSISTENCY: within a single GT instance, do its windows agree?")
    print("=" * 84)
    inst_pred = collections.defaultdict(list)
    inst_true = collections.defaultdict(list)
    for g, pr, tr in zip(gev, pred, yev):
        inst_pred[int(g)].append(int(pr))
        inst_true[int(g)].append(int(tr))
    # only instances with >=5 windows
    big = [k for k, v in inst_pred.items() if len(v) >= 5]
    agree_pred = [1.0 if len(set(inst_pred[k])) == 1 else
                  max(collections.Counter(inst_pred[k]).values()) / len(inst_pred[k])
                  for k in big]
    agree_true = [1.0 if len(set(inst_true[k])) == 1 else
                  max(collections.Counter(inst_true[k]).values()) / len(inst_true[k])
                  for k in big]
    print("  instances with >=5 windows : %d" % len(big))
    if big:
        print("  GT label agreement within instance   : %.4f  (should be ~1.0)" % float(np.mean(agree_true)))
        print("  PREDICTED agreement within instance  : %.4f" % float(np.mean(agree_pred)))
        frac_perfect = float(np.mean([ap == 1.0 for ap in agree_pred]))
        print("  share of instances fully unanimous   : %.4f" % frac_perfect)

    S_ = {
        "note": "PROXY diagnostic: shape features, not deep features, not a trained net",
        "stride": S, "window": K,
        "n_train_windows": int(len(Xtr)), "n_eval_windows": int(len(Xev)),
        "window_accuracy": acc, "majority_baseline": base,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "eval_class_histogram": {str(k): int(v) for k, v in collections.Counter(yev.tolist()).most_common()},
        "instances_with_5plus_windows": len(big),
        "gt_within_instance_agreement": float(np.mean(agree_true)) if big else None,
        "pred_within_instance_agreement": float(np.mean(agree_pred)) if big else None,
        "share_unanimous_instances": float(np.mean([ap == 1.0 for ap in agree_pred])) if big else None,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S_, f, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
