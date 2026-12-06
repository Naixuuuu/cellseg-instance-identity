"""Inspect real CellBinDB GT masks: dtype, label range, semantic-vs-instance relation.

This is the evidence generator for P0-2 (is the semantic mask a binary foreground
union or does it encode instance interfaces?) and for quantifying the upstream
uint8 truncation bug.
"""
import glob
import os

import numpy as np
import tifffile

D = r"cellseg-plan/audit\real_masks"


def analyse(p):
    a = tifffile.imread(p)
    base = os.path.basename(p)
    is_inst = "instancemask" in base
    u = np.unique(a)
    print("%-9s %s" % ("INSTANCE" if is_inst else "SEMANTIC", base))
    print("   shape=%s dtype=%s n_unique=%d min=%s max=%s" % (a.shape, a.dtype, len(u), a.min(), a.max()))
    with tifffile.TiffFile(p) as tf:
        pg = tf.pages[0]
        try:
            desc = pg.tags["ImageDescription"].value
        except Exception:
            desc = None
        print(
            "   photometric=%s bits=%s compression=%s planarconfig=%s npages=%d desc=%r"
            % (pg.photometric, pg.bitspersample, pg.compression, pg.planarconfig, len(tf.pages), str(desc)[:60])
        )
    if is_inst:
        nz = u[u > 0]
        print("   n_objects(unique nonzero labels)=%d  label_min=%d label_max=%d" % (len(nz), nz.min(), nz.max()))
        print("   labels==arange? %s" % np.array_equal(nz, np.arange(1, len(nz) + 1)))
        # gap analysis: labels > 255 present?
        print("   labels > 255 present: %s (count=%d)" % (bool((nz > 255).any()), int((nz > 255).sum())))
        # connected components under 4- and 8-connectivity, per label
        from skimage.measure import label as sklabel

        fg = a > 0
        c4 = sklabel(fg, connectivity=1).max()
        c8 = sklabel(fg, connectivity=2).max()
        print("   foreground connected components: 4-conn=%d  8-conn=%d  (n_objects=%d)" % (c4, c8, len(nz)))
        print("   => 8-conn merges %d more components than 4-conn" % (c4 - c8))
    else:
        print("   values present: %s" % (u.tolist()[:10],))
        if len(u) == 2:
            print("   ==> BINARY foreground union (no instance-ID information)")
    print()
    return a, is_inst


files = sorted(glob.glob(os.path.join(D, "*.tif")))
inst = {}
sem = {}
for p in files:
    a, is_inst = analyse(p)
    key = os.path.basename(p).replace("-instancemask.tif", "").replace("-mask.tif", "")
    (inst if is_inst else sem)[key] = (a, p)

print("=" * 78)
print("PAIRED semantic vs instance consistency")
for k in sorted(set(inst) & set(sem)):
    a_i, _ = inst[k]
    a_s, _ = sem[k]
    print("  %s" % k)
    print("     shapes equal: %s   instance=%s semantic=%s" % (a_i.shape == a_s.shape, a_i.shape, a_s.shape))
    fi = a_i > 0
    fs = a_s > 0
    inter = int((fi & fs).sum())
    union = int((fi | fs).sum())
    print(
        "     fg pixels: instance=%d semantic=%d  IoU=%.4f  semantic_only=%d  instance_only=%d"
        % (fi.sum(), fs.sum(), inter / union if union else float("nan"), int((fs & ~fi).sum()), int((fi & ~fs).sum()))
    )
    print("     semantic == (instance>0) exactly: %s" % bool(np.array_equal(fs, fi)))
print()
print("NOTE: semantic `-mask.tif` is the file the official evaluator reads;")
print("      `-instancemask.tif` is NOT referenced anywhere in cs-benchmark.")
