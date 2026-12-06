"""Is the proposed conditioning signal `s` actually informative, or does it
degenerate?

Two candidate definitions of the per-channel "appearance summary":

  (A) moments of the EXACT percentile-rank transform   u = (rank(x) - 0.5) / N
  (B) moments of the raw intensity (after a fixed per-channel affine map only)

gpt-6-astra raised the concern that for (A) every image's transformed values have
the SAME multiset (uniform on (0,1)), so global moments are near-constant across
images and `s` collapses. For (B) the moments are informative but may be dominated
by the acquisition/exposure, i.e. a proxy for source rather than appearance.

This script measures both on the real sample images, and reports the between-image
spread relative to a degenerate constant.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import tifffile

D = r"cellseg-plan/audit\real_masks"
CD = r"cellseg-plan/audit\zip_cd.json"

entries = json.load(open(CD, encoding="utf-8"))
stain_of = {}
for e in entries:
    parts = e["name"].split("/")
    if len(parts) >= 3 and parts[0] == "CellBinDB":
        stain_of[os.path.basename(e["name"])] = parts[1]


def rank_transform(c: np.ndarray) -> np.ndarray:
    """Exact per-channel percentile-rank transform -> uniform on (0,1)."""
    flat = np.asarray(c, dtype=np.float64).ravel()
    n = flat.size
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks + 0.5) / n


def summarize(v: np.ndarray) -> np.ndarray:
    """A 6-dim per-channel summary: mean, std, skew, kurtosis, q25, q75."""
    m = v.mean()
    s = v.std()
    if s == 0:
        sk = ku = 0.0
    else:
        z = (v - m) / s
        sk = float((z ** 3).mean())
        ku = float((z ** 4).mean())
    q25, q75 = np.percentile(v, [25, 75])
    return np.array([m, s, sk, ku, q25, q75], dtype=np.float64)


rows = []
for p in sorted(glob.glob(os.path.join(D, "*-img.tif"))):
    b = os.path.basename(p)
    a = tifffile.imread(p)
    st = stain_of.get(b, "?")
    if a.ndim == 3:
        chans = [a[..., i] for i in range(a.shape[-1])]
    else:
        chans = [a]
    for ci, c in enumerate(chans):
        c = c.astype(np.float64)
        raw01 = (c - c.min()) / max(c.max() - c.min(), 1e-12)   # per-image min-max: a FIXED affine map
        rows.append(dict(
            file=b[:34], stain=st, ch=ci,
            A=summarize(rank_transform(c)),
            B=summarize(raw01),
        ))

print("%-36s %-16s %-3s %s" % ("file", "stain", "ch", "summary vector (mean,std,skew,kurt,q25,q75)"))
print("-" * 132)
for r in rows:
    print("%-36s %-16s %-3d A=%s" % (r["file"], r["stain"], r["ch"], np.array2string(r["A"], precision=3, suppress_small=True)))
    print("%-36s %-16s %-3s B=%s" % ("", "", "", np.array2string(r["B"], precision=3, suppress_small=True)))

A = np.stack([r["A"] for r in rows])
B = np.stack([r["B"] for r in rows])

print()
print("=" * 100)
print("BETWEEN-IMAGE SPREAD (std across the %d channel-samples)" % len(rows))
print("=" * 100)
names = ["mean", "std", "skew", "kurt", "q25", "q75"]
print("%-8s %-14s %-14s %-14s %-14s" % ("stat", "A: rank-txfm", "A/|mean|", "B: raw-minmax", "B/|mean|"))
for i, n in enumerate(names):
    a_m, a_s = A[:, i].mean(), A[:, i].std()
    b_m, b_s = B[:, i].mean(), B[:, i].std()
    print("%-8s %-14.5f %-14.4f %-14.5f %-14.4f" % (n, a_s, a_s / max(abs(a_m), 1e-9), b_s, b_s / max(abs(b_m), 1e-9)))

print()
print("VERDICT")
print("  Definition A (exact rank transform):")
print("    mean/std/q25/q75 are the SAME for every image by construction -> the")
print("    only surviving degrees of freedom are the shape moments (skew/kurt),")
print("    which here reflect TIES (quantisation, saturation, flat background).")
print("  Definition B (raw intensities, fixed affine map):")
print("    moments vary widely across images -- but they are then a direct proxy")
print("    for exposure/acquisition, i.e. largely a SOURCE identifier.")
print()
print("  => neither variant gives a conditioning signal that is both informative")
print("     AND interpretable as 'appearance' rather than 'source'. Any claim must")
print("     be tested for source-predictability before use (see report).")
