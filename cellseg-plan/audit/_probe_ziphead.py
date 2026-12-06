"""Ad-hoc: parse ZIP local file headers from a partially downloaded CellBinDB.zip.

Purpose: determine the internal layout of the Zenodo archive (are semantic and
instance masks separate files?) without downloading the full 286 MB.
"""
import collections
import os
import struct

P = r"cellseg-plan/audit\zip_head.bin"
b = open(P, "rb").read()
print("buffer bytes:", len(b))

i = 0
entries = []
comp = collections.Counter()
while True:
    j = b.find(b"PK\x03\x04", i)
    if j < 0:
        break
    try:
        (sig, ver, flag, method, mt, md, crc, csize, usize, fnl, efl) = struct.unpack_from(
            "<IHHHHHIIIHH", b, j
        )
    except Exception:
        break
    if j + 30 + fnl > len(b):
        break
    name = b[j + 30 : j + 30 + fnl].decode("utf-8", "replace")
    entries.append((name, method, csize, usize))
    comp[method] += 1
    i = j + 30 + fnl + efl

print("local file headers found in first 8MB:", len(entries))
print("compression methods:", dict(comp))
print()

print("--- first 25 entries ---")
for n, m, c, u in entries[:25]:
    print("   m=%d csize=%-9d usize=%-9d %s" % (m, c, u, n))
print()

names = [e[0] for e in entries]
top = collections.Counter(n.split("/")[0] for n in names)
print("--- top-level tokens ---", top.most_common())
print("--- extensions ---", collections.Counter(os.path.splitext(n)[1] for n in names).most_common())
print()

print("--- entries containing 'instancemask' ---")
hit = 0
for n, m, c, u in entries:
    if "instancemask" in n.lower():
        print("   csize=%-9d usize=%-9d %s" % (c, u, n))
        hit += 1
        if hit >= 10:
            break
print("   (total with instancemask in first 8MB:", sum(1 for n, _, _, _ in entries if "instancemask" in n.lower()), ")")
print()

print("--- entries ending in -mask.tif (semantic) ---")
k = 0
for n, m, c, u in entries:
    if n.endswith("-mask.tif"):
        print("   csize=%-9d usize=%-9d %s" % (c, u, n))
        k += 1
        if k >= 10:
            break
print("   (total -mask.tif in first 8MB:", sum(1 for n, _, _, _ in entries if n.endswith("-mask.tif")), ")")
print()

print("--- directory prefixes ---")
pref = collections.Counter("/".join(n.split("/")[:-1]) for n in names)
for p_, c in pref.most_common(15):
    print("   %-40s %d" % (p_, c))
