"""Check whether the same physical source appears under multiple staining labels
and/or multiple tile resolutions in CellBinDB.

Motivation: if the same specimen (e.g. Xenium lung cancer) contributes tiles
labelled both 'HE' and 'DAPI', then the stain label is partly a function of the
extraction/tiling pipeline rather than of the biological stain alone. That would
make any stain-conditioned architecture a potential pipeline-artefact learner.
"""
import collections
import re

import openpyxl

P = r"cellseg-plan/audit\CellBinDB_Image_Archive.xlsx"
rows = list(openpyxl.load_workbook(P, read_only=True, data_only=True)["Sheet1"].iter_rows(values_only=True))
hdr, data = rows[0], rows[1:]

print("columns:", hdr)
print("n rows:", len(data))
print()


def source_group(fn):
    """Best-effort source-group key inferred from the filename (see audit notes)."""
    s = str(fn).strip()
    m = re.match(r"^(.+?)-x\d+_y\d+_w\d+_h\d+$", s)
    if m:
        return m.group(1)
    m = re.match(r"^(HH799999864GO_W8)_\d+_\d+$", s)
    if m:
        return m.group(1)
    m = re.match(r"^(.*?)_image_\d+$", s)
    if m:
        return m.group(1)
    return s


# group -> set of (stain, source, species, tissue, size)
g = collections.defaultdict(set)
for r in data:
    g[source_group(r[0])].add(
        (str(r[7]).strip(), str(r[9]).strip(), str(r[5]).strip(), str(r[6]).strip(), str(r[4]).strip())
    )

print("=" * 78)
print("SOURCE GROUPS SPANNING >1 STAINING TYPE")
print("=" * 78)
multi_stain = {k: v for k, v in g.items() if len({x[0] for x in v}) > 1}
print("count:", len(multi_stain), "of", len(g), "groups")
for k, v in sorted(multi_stain.items(), key=lambda kv: -len(kv[1])):
    print("  %s" % k)
    for stain, src, sp, tis, sz in sorted(v):
        print("      stain=%-6s source=%-18s species=%-7s tissue=%-16s size=%s" % (stain, src, sp, tis, sz))
print()

print("=" * 78)
print("SOURCE GROUPS SPANNING >1 TILE RESOLUTION")
print("=" * 78)
multi_size = {k: v for k, v in g.items() if len({x[4] for x in v}) > 1}
print("count:", len(multi_size), "of", len(g), "groups")
for k, v in sorted(multi_size.items(), key=lambda kv: -len(kv[1]))[:12]:
    sizes = sorted({x[4] for x in v})
    stains = sorted({x[0] for x in v})
    n = collections.Counter(str(r[0]) and source_group(r[0]) for r in data)
    print("  %-45s sizes=%s stains=%s n_tiles=%d" % (k, sizes, stains, n[k]))
print()

print("=" * 78)
print("TISSUE x STAIN cross-tab (does tissue determine stain?)")
print("=" * 78)
ct = collections.Counter((str(r[6]).strip(), str(r[7]).strip()) for r in data)
tissues = sorted({t for t, _ in ct})
print("  %-18s %s" % ("tissue", "  ".join("%-7s" % s for s in ["DAPI", "HE", "mIF", "ssDNA"])))
for t in tissues:
    cells = [ct.get((t, s), 0) for s in ["DAPI", "HE", "mIF", "ssDNA"]]
    if sum(cells) >= 8:
        print("  %-18s %s" % (t, "  ".join("%-7d" % c for c in cells)))
print()

print("=" * 78)
print("SOURCE GROUPS: species / tissue / stain consistency (is a group homogeneous?)")
print("=" * 78)
inhom = 0
for k, v in g.items():
    if len({x[2] for x in v}) > 1 or len({x[3] for x in v}) > 1:
        inhom += 1
        print("  %s -> species=%s tissue=%s" % (k, sorted({x[2] for x in v}), sorted({x[3] for x in v})))
print("groups with inconsistent species or tissue:", inhom)
