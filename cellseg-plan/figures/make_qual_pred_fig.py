"""Qualitative model-prediction figure: GT vs baseline vs ours on two test tiles.

Predictions are the saved per-tile probability maps from the training run
(`/root/work/pred/{A2FT,B0FT}_s1037/*.npz`), decoded locally with the shared
watershed parameters of train/evaluate.py so that the comparison is like-for-like.
PQ values come from the authoritative per-image CSV, not from this decode.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train"
sys.path.insert(0, str(TRAIN))
from evaluate import watershed_instances  # noqa: E402

MM = 1 / 25.4
PROJ = HERE.parents[2]
QUAL = PROJ / "tmp" / "qual"
CSV = PROJ / "data" / "round-01" / "per_image"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
})
BLUE, GREEN, GRAY, RED, INK = "#28649A", "#26734D", "#626970", "#AD4141", "#202830"


def colours(labels: np.ndarray) -> np.ndarray:
    out = np.ones((*labels.shape, 3))
    ids = np.unique(labels[labels > 0])
    golden = 0.618033988749895
    for k, lab in enumerate(ids):
        out[labels == lab] = hsv_to_rgb(np.array([(k * golden) % 1.0,
                                                  0.6 + 0.3 * (k % 3) / 2.0,
                                                  0.72 + 0.2 * (k % 2)]))
    return out


def pq_of(tile_key: str, arm: str) -> float:
    rows = list(csv.DictReader(open(CSV / f"{arm}_s1037.csv", encoding="utf-8")))
    for r in rows:
        if r["tile_id"].replace("/", "__") == tile_key:
            return float(r["pq_corrected"])
    raise KeyError(tile_key)


def decode(npz_path: Path) -> np.ndarray:
    d = np.load(npz_path)
    sem = d["sem"].astype(np.float32)
    bnd = d["bnd"].astype(np.float32) if "bnd" in d.files else None
    return watershed_instances(sem, bnd)


def main() -> None:
    tiles = json.load(open(PROJ / "tmp" / "qual_tiles.json"))
    best = next(t for t in tiles if t["tile"].endswith("Xenium_V1_human_Pancreas_FFPE_he_image_4635"))
    worst = next(t for t in tiles if "X98668W8-x10032_y11405" in t["tile"])
    picks = [("best-case tile", best, "best"), ("worst-case tile", worst, "worst")]

    W, H = 192.0, 96.0
    fig, axes = plt.subplots(2, 3, figsize=(W * MM, H * MM))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.02, wspace=0.02, hspace=0.30)

    for row, (label, pick, tag) in enumerate(picks):
        gt = np.array(Image.open(QUAL / f"{tag}_gt.tif"))
        lab_gt = gt.astype(np.int32)
        lab_b = decode(QUAL / f"{tag}_B.npz").astype(np.int32)
        lab_a = decode(QUAL / f"{tag}_A.npz").astype(np.int32)

        gid = {int(v): k for k, v in enumerate(np.unique(lab_gt[lab_gt > 0]))}

        def colour_by_reference(pred):
            """Colour every prediction with the colour of the ground-truth object it overlaps most."""
            rgb = np.ones((*pred.shape, 3))
            golden = 0.618033988749895
            for p in np.unique(pred[pred > 0]):
                sel = pred == p
                vals, counts = np.unique(lab_gt[sel], return_counts=True)
                best = 0
                for v, c in zip(vals, counts):
                    if v > 0 and c > best:
                        best, bestv = c, int(v)
                if best == 0:
                    rgb[sel] = (0.85, 0.85, 0.85)
                    continue
                k = gid[bestv]
                rgb[sel] = hsv_to_rgb(np.array([(k * golden) % 1.0,
                                                0.6 + 0.3 * (k % 3) / 2.0,
                                                0.72 + 0.2 * (k % 2)]))
            return rgb

        panels = [
            (colours(lab_gt), f"ground truth · {len(np.unique(lab_gt[lab_gt > 0]))} instances", GRAY),
            (colour_by_reference(lab_b), f"baseline B0FT · {lab_b.max()} pred · PQ {pick['pq_b']:.3f}", BLUE),
            (colour_by_reference(lab_a), f"ours A2FT · {lab_a.max()} pred · PQ {pick['pq_a']:.3f}", GREEN),
        ]
        for col, (rgb, title, colr) in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(rgb)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(colr); s.set_linewidth(0.9)
            ax.set_title(title, fontsize=6.0, color=colr, pad=2.5)
        axes[row][0].text(0.015, 0.975, label, transform=axes[row][0].transAxes,
                          fontsize=6.0, color="white", weight="bold", va="top",
                          bbox=dict(facecolor=INK, alpha=0.8, pad=1.6, lw=0))
        d = pick["pq_a"] - pick["pq_b"]
        fig.text(0.005, 0.965 - row * 0.497,
                 f"{label}:  Δ = {d:+.4f}   (n_pred {pick['np_a']} vs {pick['np_b']},  ground truth {pick['ngt']})",
                 fontsize=6.2, color=GREEN if d > 0 else RED, weight="bold")

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_qual_pred.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("wrote", HERE / "fig_qual_pred.pdf")


if __name__ == "__main__":
    main()
