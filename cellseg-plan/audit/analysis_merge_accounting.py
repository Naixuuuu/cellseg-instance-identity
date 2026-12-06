"""Exact accounting of instance identities destroyed by the binary + 8-connectivity path,
with the one degenerate annotation separated out.

WHY THIS EXISTS
---------------
The cohort-level figure quoted in earlier drafts ("8-connectivity merges 6,448 instances,
94.4% of them H&E") is arithmetically exact but dominated by a single tile whose
`-instancemask.tif` is not an instance labelling at all: 5,500 labels, median area 1 px.
Reporting the aggregate without the split overstates the defect by ~6.5x.

WHAT IS COMPUTED (all 1,044 released instance masks)
----------------------------------------------------
For each tile, from the instance mask only (the semantic mask is, by the project's own
measurement, exactly `instance > 0`, so no download is needed):

  n_labels            distinct nonzero label values
  cc4 / cc8           connected components of the binary foreground under 4- / 8-connectivity
                      (cc8 is exactly what the pinned evaluator produces, because it fed the
                      binary semantic mask through label(..., connectivity=2))
  merged_by_8conn     n_labels - cc8   instances that end up sharing a component
  merged_by_4conn     n_labels - cc4   instances already lost before connectivity is relaxed
  diag_only           cc4 - cc8        instances lost only because 8-connectivity bridges a
                      diagonal contact

A tile is flagged DEGENERATE if more than half of its labels are <= 4 px, or its median
label area is <= 4 px. The flag is data-driven, not hardcoded to a filename.

Writes audit/analysis_merge_accounting.json. No number is typed by hand.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
import openpyxl
import tifffile
from scipy import ndimage as ndi

AUDIT = os.path.dirname(os.path.abspath(__file__))
INST = os.path.join(AUDIT, "instances")
XLSX = os.path.join(AUDIT, "CellBinDB_Image_Archive.xlsx")
OUT = os.path.join(AUDIT, "analysis_merge_accounting.json")

S4 = ndi.generate_binary_structure(2, 1)
S8 = ndi.generate_binary_structure(2, 2)

SMALL_PX = 4          # "one-pixel-ish" label threshold
SMALL_FRAC = 0.5      # majority of labels are one-pixel-ish -> not an instance labelling


def load_stain_map():
    """instance-mask basename -> stain, from the official workbook."""
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)["Sheet1"]
    rows = list(ws.iter_rows(values_only=True))[1:]
    out = {}
    for r in rows:
        base = os.path.basename(str(r[3]).strip())
        out[base] = str(r[7]).strip()
    return out


def analyse_one(path):
    a = tifffile.imread(path).astype(np.int64, copy=False)
    fg = a > 0
    labels, counts = np.unique(a[fg], return_counts=True)
    n_labels = int(labels.size)
    med_area = float(np.median(counts)) if n_labels else 0.0
    small_frac = float((counts <= SMALL_PX).mean()) if n_labels else 0.0
    if not fg.any():
        cc4 = cc8 = 0
    else:
        cc4 = int(ndi.label(fg, structure=S4)[1])
        cc8 = int(ndi.label(fg, structure=S8)[1])
    return dict(
        n_labels=n_labels,
        cc4=cc4,
        cc8=cc8,
        merged_by_8conn=n_labels - cc8,
        merged_by_4conn=n_labels - cc4,
        diag_only=cc4 - cc8,
        median_label_px=med_area,
        small_label_fraction=round(small_frac, 4),
        degenerate=bool(n_labels and (med_area <= SMALL_PX or small_frac > SMALL_FRAC)),
    )


def summarise(recs, label):
    aff = [r for r in recs if r["merged_by_8conn"] > 0]
    m = np.array([r["merged_by_8conn"] for r in recs], dtype=np.int64)
    nz = np.sort(m[m > 0])[::-1]
    return dict(
        cohort=label,
        tiles=len(recs),
        tiles_with_labels=int(sum(1 for r in recs if r["n_labels"] > 0)),
        total_labels=int(sum(r["n_labels"] for r in recs)),
        tiles_affected=len(aff),
        tiles_affected_pct=round(100.0 * len(aff) / len(recs), 2),
        instances_merged=int(m.sum()),
        merged_pct_of_labels=round(100.0 * m.sum() / max(1, sum(r["n_labels"] for r in recs)), 3),
        merged_per_affected_tile_median=float(np.median(nz)) if len(nz) else 0.0,
        merged_per_affected_tile_mean=round(float(nz.mean()), 2) if len(nz) else 0.0,
        merged_per_affected_tile_max=int(nz.max()) if len(nz) else 0,
        instances_merged_by_4conn_only=int(sum(r["merged_by_4conn"] for r in recs)),
        instances_merged_by_diagonal_only=int(sum(r["diag_only"] for r in recs)),
    )


def per_group(recs, key):
    out = {}
    for g in sorted({r[key] for r in recs}):
        sub = [r for r in recs if r[key] == g]
        m = np.array([r["merged_by_8conn"] for r in sub], dtype=np.int64)
        nz = m[m > 0]
        out[g] = dict(
            tiles=len(sub),
            tiles_affected=int(len(nz)),
            instances_merged=int(m.sum()),
            max_per_tile=int(m.max()) if len(m) else 0,
            median_per_affected_tile=float(np.median(nz)) if len(nz) else 0.0,
        )
    return out


def main():
    stain = load_stain_map()
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("instance masks: %d" % len(files))
    recs = []
    for i, p in enumerate(files, 1):
        base = os.path.basename(p)
        r = analyse_one(p)
        r["file"] = base
        r["stain"] = stain.get(base.split("__", 1)[-1], "?")
        recs.append(r)
        if i % 200 == 0:
            print("  %d/%d" % (i, len(files)), flush=True)

    degenerate = [r for r in recs if r["degenerate"]]
    clean = [r for r in recs if not r["degenerate"]]

    out = dict(
        definition=dict(
            merged_by_8conn="n_labels - cc8; cc8 = components of the binary foreground under "
                            "8-connectivity, which is what the pinned evaluator computes",
            diag_only="cc4 - cc8; instances lost only because 8-connectivity bridges a diagonal",
            degenerate_tile="median label area <= %d px or > %.0f%% of labels <= %d px"
                            % (SMALL_PX, 100 * SMALL_FRAC, SMALL_PX),
        ),
        all_tiles=summarise(recs, "all"),
        excluding_degenerate=summarise(clean, "excluding_degenerate"),
        degenerate_tiles=[dict(file=r["file"], stain=r["stain"], n_labels=r["n_labels"],
                               cc4=r["cc4"], cc8=r["cc8"],
                               median_label_px=r["median_label_px"],
                               small_label_fraction=r["small_label_fraction"],
                               merged_by_8conn=r["merged_by_8conn"]) for r in degenerate],
        per_stain_all=per_group(recs, "stain"),
        per_stain_excluding_degenerate=per_group(clean, "stain"),
        per_tile=recs,
    )
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print()
    for k in ("all_tiles", "excluding_degenerate"):
        s = out[k]
        print("%-24s tiles %4d | affected %3d (%5.2f%%) | merged %5d (%6.3f%% of labels) "
              "| median %4.1f | max %4d"
              % (k, s["tiles"], s["tiles_affected"], s["tiles_affected_pct"],
                 s["instances_merged"], s["merged_pct_of_labels"],
                 s["merged_per_affected_tile_median"], s["merged_per_affected_tile_max"]))
    print()
    print("degenerate tiles: %d" % len(degenerate))
    for r in degenerate:
        print("  %s  labels=%d median_px=%.1f" % (r["file"], r["n_labels"], r["median_label_px"]))
    print()
    print("per stain (excluding degenerate):")
    for g, s in out["per_stain_excluding_degenerate"].items():
        print("  %-8s tiles %4d affected %3d merged %4d max %4d"
              % (g, s["tiles"], s["tiles_affected"], s["instances_merged"], s["max_per_tile"]))
    print()
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
