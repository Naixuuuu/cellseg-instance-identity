"""Generate the verified data tables for AUDIT_REPORT.md.

This script writes ONLY numbers that are read directly out of the audit
artefacts on disk -- no hand-typed values, so nothing here can drift from the
measured results or be silently invented. Prose is added to the report by hand;
this file supplies the tables.

Inputs:
  audit/instance_audit_summary.json   (from instance_audit.py, 1,044 tiles)
  audit/instance_audit.csv            (per-image records)
Outputs:
  audit/tables_for_report.md          (markdown tables)
"""
from __future__ import annotations

import collections
import csv
import json
import os

AUDIT = r"cellseg-plan/audit"
SUMMARY = os.path.join(AUDIT, "instance_audit_summary.json")
CSV = os.path.join(AUDIT, "instance_audit.csv")
OUT = os.path.join(AUDIT, "tables_for_report.md")

S = json.load(open(SUMMARY, encoding="utf-8"))
rows = list(csv.DictReader(open(CSV, encoding="utf-8")))

L = []
w = L.append

w("<!-- GENERATED FILE - do not edit by hand.")
w("     Produced by make_report_tables.py from instance_audit_summary.json")
w("     and instance_audit.csv. Every number below is read from those files. -->")
w("")

w("## Table A1 - Cohort-level instance-mask audit (all 1,044 tiles)")
w("")
w("| Quantity | Value |")
w("|---|---|")
w("| Tiles audited | %d |" % S["n_images"])
w("| Label dtypes observed | `%s` |" % ", ".join("%s x%d" % (k, v) for k, v in S["dtypes"].items()))
w("| Minimum nonzero label value (all tiles) | %s |" % ", ".join(str(k) for k in S["label_min_values"]))
w("| Total instance labels | %s |" % f"{S['total_labels']:,}")
w("| Instances per tile: min / median / max | %d / %.0f / %d |" % (
    S["labels_per_image"]["min"], S["labels_per_image"]["median"], S["labels_per_image"]["max"]))
w("| Tiles carrying any label > 255 | %d |" % S["images_with_label_gt255"])
w("| Largest label value observed | %s |" % f"{S['max_label_observed']:,}")
w("| Tiles with diagonal contact between distinct instances | %d |" % S["images_with_diag_contact"])
w("| Tiles where 8-connectivity merges distinct instances | %d |" % S["images_where_8conn_merges_instances"])
w("| Total instances merged by 8-connectivity | %s |" % f"{S['total_instances_merged_by_8conn']:,}")
w("| Tiles with fragmented instances (one label, >1 component) | %d |" % S["images_with_fragmented_instances"])
w("| Total fragmented instances | %d |" % S["total_fragmented_instances"])
w("| Pixel foreground fraction: min / median / max | %.4f / %.4f / %.4f |" % (
    S["fg_fraction"]["min"], S["fg_fraction"]["median"], S["fg_fraction"]["max"]))
w("| Source groups (inferred from filenames) | %d |" % S["n_source_groups"])
w("")

w("## Table A2 - Per-staining breakdown")
w("")
w("| Staining | Tiles | Instances (median) | Foreground fraction (median) | Tiles with diagonal contact | Instances merged by 8-conn | Source groups |")
w("|---|---|---|---|---|---|---|")
for st, d in sorted(S["per_stain"].items()):
    w("| %s | %d | %.1f | %.4f | %d | %s | %d |" % (
        st, d["n_images"], d["labels_median"], d["fg_median"],
        d["images_with_diag_contact"], f"{d['instances_merged_by_8conn']:,}", d["n_source_groups"]))
w("")

w("## Table A3 - Source groups by tile count (distribution)")
w("")
cnt = collections.Counter(r["source_group"] for r in rows)
sizes = sorted(cnt.values())
nk = collections.Counter(sizes)
w("| Tiles in the group | Number of source groups |")
w("|---|---|")
for k in sorted(nk):
    w("| %d | %d |" % (k, nk[k]))
w("")
w("Total source groups: %d; total tiles: %d." % (len(cnt), sum(cnt.values())))
w("")
w("Largest groups:")
w("")
w("| Source group | Tiles |")
w("|---|---|")
for g, n in cnt.most_common(10):
    w("| `%s` | %d |" % (g, n))
w("")

w("## Table A4 - Tiles with the most instances (top 10)")
w("")
top = sorted(rows, key=lambda r: -int(r["n_labels"]))[:10]
w("| Tile | Staining | Instances | Foreground fraction |")
w("|---|---|---|---|")
for r in top:
    w("| `%s` | %s | %s | %.4f |" % (r["file"], r["stain"], f"{int(r['n_labels']):,}", float(r["fg_fraction"])))
w("")

w("## Table A5 - Tiles carrying labels > 255 (all %d)" % S["images_with_label_gt255"])
w("")
gt = [r for r in rows if int(r["n_labels_gt255"]) > 0]
gt.sort(key=lambda r: -int(r["label_max"]))
w("| Tile | Staining | Instances | Largest label | Labels > 255 |")
w("|---|---|---|---|---|")
for r in gt:
    w("| `%s` | %s | %s | %s | %d |" % (
        r["file"], r["stain"], f"{int(r['n_labels']):,}", f"{int(r['label_max']):,}", int(r["n_labels_gt255"])))
w("")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("wrote %s (%d lines)" % (OUT, len(L)))
print()
print("sanity: images=%d total_labels=%s merged=%s diag_tiles=%d gt255_tiles=%d groups=%d" % (
    S["n_images"], S["total_labels"], S["total_instances_merged_by_8conn"],
    S["images_with_diag_contact"], S["images_with_label_gt255"], S["n_source_groups"]))
