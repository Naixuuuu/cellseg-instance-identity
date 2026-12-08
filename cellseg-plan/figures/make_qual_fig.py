"""Qualitative figure for the evaluation claim: what the pinned pipeline does to ground-truth identity.

Reads one CellBinDB tile (image + instance mask) straight out of the zip, re-runs the
binary-buffer + 8-connectivity step that the public evaluation performs, and draws
(a) the image, (b) the ground-truth identities, (c) the instances the pinned path sees.
No model predictions are involved: the claim under test is about the evaluator.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image
from scipy import ndimage as ndi

MM = 1 / 25.4
FIG_DIR = Path(__file__).resolve().parent
ZIP = FIG_DIR.parents[2] / "tmp" / "cellbindb" / "CellBinDB.zip"
CAND = FIG_DIR.parents[2] / "tmp" / "qual_candidates.json"

BLUE, GREEN, GRAY, RED, INK = "#28649A", "#26734D", "#626970", "#AD4141", "#202830"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def distinct_colours(labels: np.ndarray) -> np.ndarray:
    """One visually distinct colour per positive label, background white."""
    out = np.ones((*labels.shape, 3), dtype=float)
    ids = np.unique(labels[labels > 0])
    golden = 0.618033988749895
    for k, lab in enumerate(ids):
        h = (k * golden) % 1.0
        s = 0.55 + 0.35 * ((k % 3) / 2.0)
        v = 0.72 + 0.22 * ((k % 2))
        rgb = hsv_to_rgb(np.array([h, s, v]))
        out[labels == lab] = rgb
    return out


def main() -> None:
    z = zipfile.ZipFile(ZIP)
    rows = json.load(open(CAND))
    pick = next(r for r in rows if r["lost"] >= 10 and r["ids"] < 300)
    name = pick["name"]
    img_name = name.replace("-instancemask", "-img")

    im = Image.open(io.BytesIO(z.read(img_name)))
    img = np.array(im).astype(float)
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    lo, hi = np.percentile(img, (1, 99))
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)

    gt = np.array(Image.open(io.BytesIO(z.read(name))))
    fg = gt > 0
    comp, n_comp = ndi.label(fg, structure=np.ones((3, 3), int))
    gt_ids = np.unique(gt[fg])

    # which GT identities are absorbed into a multi-identity component
    merged_ids = set()
    for c in range(1, n_comp + 1):
        ids = np.unique(gt[comp == c])
        ids = ids[ids > 0]
        if len(ids) > 1:
            merged_ids.update(int(i) for i in ids)

    W, H = 192.0, 62.0
    fig, axes = plt.subplots(1, 3, figsize=(W * MM, H * MM))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.03, wspace=0.03)

    for ax, title in zip(axes, ("(a) image", "(b) ground truth: one colour per identity",
                                "(c) pinned path: binary buffer + 8-connectivity")):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRAY)
            s.set_linewidth(0.5)
        ax.set_title(title, fontsize=6.4, color=INK, pad=3)

    axes[0].imshow(img, cmap="gray")

    # (b) ground truth: one colour per identity, thin white seams between identities
    ids_sorted = np.sort(gt_ids)
    colour_of = {}
    golden = 0.618033988749895
    for k, lab in enumerate(ids_sorted):
        colour_of[int(lab)] = hsv_to_rgb(np.array([(k * golden) % 1.0,
                                                   0.6 + 0.3 * (k % 3) / 2.0,
                                                   0.75 + 0.2 * (k % 2)]))
    rgb_gt = np.ones((*gt.shape, 3))
    for lab, c in colour_of.items():
        rgb_gt[gt == lab] = c
    axes[1].imshow(rgb_gt)
    seam = fg & ~ndi.binary_erosion(fg, np.ones((3, 3)))
    axes[1].imshow(np.where(seam, 0.0, np.nan), cmap="gray", vmin=0, vmax=1, alpha=0.55)

    # (c) pinned path: the same palette, but every component takes the colour of its
    # lowest identity --- a merged pair becomes one continuous colour region
    rgb_pin = np.ones((*gt.shape, 3))
    for c in range(1, n_comp + 1):
        sel = comp == c
        ids_here = np.unique(gt[sel])
        ids_here = ids_here[ids_here > 0]
        if len(ids_here) == 0:
            continue
        rgb_pin[sel] = colour_of[int(ids_here.min())]
    axes[2].imshow(rgb_pin)
    cedge = (comp > 0) & ~ndi.binary_erosion(comp > 0, np.ones((3, 3)))
    axes[2].imshow(np.where(cedge, 0.0, np.nan), cmap="gray", vmin=0, vmax=1, alpha=0.5)

    # mark three absorbed identities with red rings in both panels
    marked = 0
    for c in range(1, n_comp + 1):
        sel = comp == c
        ids_here = np.unique(gt[sel])
        ids_here = ids_here[ids_here > 0]
        if len(ids_here) > 1 and marked < 3:
            ys, xs = np.nonzero(sel)
            cy, cx = ys.mean(), xs.mean()
            r = 0.18 * min(gt.shape)
            for ax in (axes[1], axes[2]):
                ax.add_patch(plt.Circle((cx, cy), r, fill=False, edgecolor="#B00020",
                                        linewidth=0.9))
            marked += 1

    axes[1].text(0.02, 0.03, f"{len(gt_ids)} identities", transform=axes[1].transAxes,
                 fontsize=5.6, color="white", weight="bold",
                 bbox=dict(facecolor=INK, alpha=0.75, pad=1.6, lw=0))
    axes[2].text(0.02, 0.03, f"{n_comp} instances  ({len(gt_ids) - n_comp} lost)",
                 transform=axes[2].transAxes, fontsize=5.6, color="white", weight="bold",
                 bbox=dict(facecolor=RED, alpha=0.9, pad=1.6, lw=0))

    fig.text(0.005, 0.955, f"tile {name.split('/')[-2]}", fontsize=5.4, color=GRAY)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_qual_identity.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    print("wrote", FIG_DIR / "fig_qual_identity.pdf", "| ids", len(gt_ids), "comps", n_comp,
          "| merged ids", len(merged_ids))


if __name__ == "__main__":
    main()
