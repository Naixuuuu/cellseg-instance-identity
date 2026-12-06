"""Full-cohort audit of CellBinDB instance masks + the official evaluator's
connectivity semantics.

Answers, over all 1,044 tiles:
  (1) dtype / label range / object count  -> is the uint8 truncation ever triggered?
  (2) do 4- and 8-connectivity disagree?  -> are there diagonal contacts?
  (3) does `label(foreground, connectivity=2)` merge distinct GT instances?
      -> this is exactly what the official evaluator does, so it measures how
         much instance identity the official pipeline destroys.
  (4) do any instances consist of >1 connected component (fragmented instances)?
  (5) source-group structure, and how objects-per-tile distributes by group.

All counts are computed with scipy.ndimage.label (fast, C implementation).
Writes per-image CSV + a JSON summary.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import re

import numpy as np
import openpyxl
import tifffile
from scipy import ndimage as ndi

AUDIT = r"cellseg-plan/audit"
INST = os.path.join(AUDIT, "instances")
XLSX = os.path.join(AUDIT, "CellBinDB_Image_Archive.xlsx")
OUT_CSV = os.path.join(AUDIT, "instance_audit.csv")
OUT_JSON = os.path.join(AUDIT, "instance_audit_summary.json")

STRUCT4 = ndi.generate_binary_structure(2, 1)
STRUCT8 = ndi.generate_binary_structure(2, 2)


def load_archive():
    """Map instance-mask filename -> (stain, source, species, tissue, size, source_group)."""
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)["Sheet1"]
    rows = list(ws.iter_rows(values_only=True))[1:]
    out = {}
    for r in rows:
        inst_name = str(r[3]).strip()
        base = os.path.basename(inst_name)
        out[base] = {
            "stain": str(r[7]).strip(),
            "data_source": str(r[9]).strip(),
            "species": str(r[5]).strip(),
            "tissue": str(r[6]).strip(),
            "size": str(r[4]).strip(),
            "source_group": source_group(str(r[0]).strip()),
        }
    return out


def source_group(fn: str) -> str:
    m = re.match(r"^(.+?)-x\d+_y\d+_w\d+_h\d+$", fn)
    if m:
        return m.group(1)
    m = re.match(r"^(HH799999864GO_W8)_\d+_\d+$", fn)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)_image_\d+$", fn)
    if m:
        return m.group(1)
    return fn


def analyse(a: np.ndarray):
    """Return the audit record for one instance mask (int32 view, no uint8 anywhere)."""
    a = np.asarray(a)
    dtype_in = str(a.dtype)
    if a.ndim != 2:
        raise ValueError("expected 2D, got shape %s" % (a.shape,))
    a32 = a.astype(np.int32, copy=False)

    fg = a32 > 0
    labels = np.unique(a32[fg]) if fg.any() else np.array([], dtype=np.int32)

    n_labels = int(labels.size)
    lab_min = int(labels.min()) if n_labels else 0
    lab_max = int(labels.max()) if n_labels else 0
    n_gt_255 = int(labels[labels > 255].size)

    if fg.any():
        cc4 = int(ndi.label(fg, structure=STRUCT4)[1])
        cc8 = int(ndi.label(fg, structure=STRUCT8)[1])
        _, n_inst8 = ndi.label(a32, structure=STRUCT8)
        _, n_inst4 = ndi.label(a32, structure=STRUCT4)
    else:
        cc4 = cc8 = n_inst8 = n_inst4 = 0

    # fragmented instances: for each label, how many 4-connected pieces?
    frag = 0
    if n_labels:
        for lb in labels:
            _, k = ndi.label(a32 == lb, structure=STRUCT4)
            if k > 1:
                frag += 1

    return dict(
        dtype=dtype_in,
        n_labels=n_labels,
        label_min=lab_min,
        label_max=lab_max,
        n_labels_gt255=n_gt_255,
        cc_4conn=cc4,
        cc_8conn=cc8,
        diag_merge_4_vs_8=cc4 - cc8,
        n_inst_4conn=n_inst4,
        n_inst_8conn=n_inst8,
        inst_merge_by_8conn=n_labels - n_inst8,
        n_fragmented_instances=frag,
        fg_fraction=float(fg.mean()),
    )


def main() -> None:
    arch = load_archive()
    files = sorted(glob.glob(os.path.join(INST, "*.tif")))
    print("instance masks on disk: %d" % len(files))
    if not files:
        print("nothing to do -- run fetch_all_instances.py first")
        return

    recs = []
    missing_meta = 0
    for i, p in enumerate(files, 1):
        base = os.path.basename(p).split("__", 1)[-1]
        meta = arch.get(base)
        if meta is None:
            missing_meta += 1
            meta = {"stain": "?", "data_source": "?", "species": "?", "tissue": "?", "size": "?", "source_group": "?"}
        a = tifffile.imread(p)
        r = analyse(a)
        r.update(meta)
        r["file"] = base
        r["h"], r["w"] = int(a.shape[0]), int(a.shape[1])
        recs.append(r)
        if i % 100 == 0 or i == len(files):
            print("  %d/%d" % (i, len(files)), flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    print("wrote %s" % OUT_CSV)
    if missing_meta:
        print("WARNING: %d files had no xlsx metadata row" % missing_meta)

    # ---------------- summary ----------------
    def col(k):
        return np.array([r[k] for r in recs])

    S = {}
    S["n_images"] = len(recs)
    S["dtypes"] = dict(collections.Counter(r["dtype"] for r in recs))
    S["label_min_values"] = dict(collections.Counter(int(r["label_min"]) for r in recs))
    S["total_labels"] = int(col("n_labels").sum())
    S["images_with_label_gt255"] = int((col("n_labels_gt255") > 0).sum())
    S["max_label_observed"] = int(col("label_max").max())
    S["images_with_diag_contact"] = int((col("diag_merge_4_vs_8") > 0).sum())
    S["images_where_8conn_merges_instances"] = int((col("inst_merge_by_8conn") > 0).sum())
    S["total_instances_merged_by_8conn"] = int(col("inst_merge_by_8conn").sum())
    S["images_with_fragmented_instances"] = int((col("n_fragmented_instances") > 0).sum())
    S["total_fragmented_instances"] = int(col("n_fragmented_instances").sum())
    S["labels_per_image"] = {
        "min": int(col("n_labels").min()),
        "median": float(np.median(col("n_labels"))),
        "max": int(col("n_labels").max()),
    }
    S["fg_fraction"] = {
        "min": float(col("fg_fraction").min()),
        "median": float(np.median(col("fg_fraction"))),
        "max": float(col("fg_fraction").max()),
    }
    S["n_source_groups"] = len({r["source_group"] for r in recs})
    S["n_stain_values"] = dict(collections.Counter(r["stain"] for r in recs))
    S["n_data_sources"] = dict(collections.Counter(r["data_source"] for r in recs))

    # per stain
    per = {}
    for st in sorted({r["stain"] for r in recs}):
        sub = [r for r in recs if r["stain"] == st]
        per[st] = {
            "n_images": len(sub),
            "labels_median": float(np.median([r["n_labels"] for r in sub])),
            "fg_median": float(np.median([r["fg_fraction"] for r in sub])),
            "images_with_diag_contact": int(sum(1 for r in sub if r["diag_merge_4_vs_8"] > 0)),
            "instances_merged_by_8conn": int(sum(r["inst_merge_by_8conn"] for r in sub)),
            "n_source_groups": len({r["source_group"] for r in sub}),
        }
    S["per_stain"] = per

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for k, v in S.items():
        if k in ("per_stain",):
            continue
        print("  %-38s %s" % (k, v))
    print()
    print("per stain:")
    for st, d in S["per_stain"].items():
        print("  %-18s %s" % (st, d))
    print()
    print("wrote %s" % OUT_JSON)


if __name__ == "__main__":
    main()
