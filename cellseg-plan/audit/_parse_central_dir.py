"""Ad-hoc: parse the CellBinDB.zip central directory from a fetched tail slice.

Reads the End Of Central Directory + ZIP64 records, walks CD entries, and
reports the archive layout plus the EOCD/CD consistency (so we know the tail
slice is complete).
"""
import collections
import os
import struct

TAIL = r"cellseg-plan/audit\zip_tail.bin"
TAIL_START = 283859060
TAIL_LEN = 2097152

t = open(TAIL, "rb").read()
print("tail bytes:", len(t))

SIG_CD = b"PK\x01\x02"
SIG_EOCD = b"PK\x05\x06"
SIG_Z64_EOCD = b"PK\x06\x06"
SIG_Z64_LOC = b"PK\x06\x07"

# --- locate EOCD (scan backwards; comment is empty here) ---
eocd = t.rfind(SIG_EOCD)
print("EOCD found at tail offset", eocd)
(
    sig,
    dsk,
    cd_dsk,
    n_this,
    n_total,
    cd_size,
    cd_off,
    clen,
) = struct.unpack_from("<IHHHHIIH", t, eocd)
print("  entries_this_disk=%d entries_total=%d cd_size=%d cd_offset=%d comment_len=%d" % (n_this, n_total, cd_size, cd_off, clen))

z64 = t.rfind(SIG_Z64_EOCD)
has_z64 = z64 >= 0 and z64 < eocd
print("ZIP64 EOCD present:", has_z64, "at tail offset", z64)
if has_z64:
    (s2, sz, vmade, vneed, dsk2, cd_dsk2, n_this2, n_total2, cd_size2, cd_off2) = struct.unpack_from(
        "<IQHHIIQQQQ", t, z64
    )
    print("  z64: entries_total=%d cd_size=%d cd_offset=%d" % (n_total2, cd_size2, cd_off2))
    n_total, cd_size, cd_off = n_total2, cd_size2, cd_off2

# --- CD location within our tail slice ---
cd_tail_off = cd_off - TAIL_START
print("CD offset within tail slice:", cd_tail_off, "(>=0 means fully contained:", cd_tail_off >= 0, ")")
print("CD fully inside tail slice:", cd_tail_off >= 0 and cd_tail_off + cd_size <= len(t))

# --- walk CD ---
pos = cd_tail_off
entries = []
while pos + 46 <= len(t) and t[pos : pos + 4] == SIG_CD:
    (
        sig,
        vmade,
        vneed,
        flag,
        method,
        mt,
        md,
        crc,
        csize,
        usize,
        fnl,
        efl,
        cl,
        dsk,
        iattr,
        eattr,
        lho,
    ) = struct.unpack_from("<IHHHHHHIIIHHHHHII", t, pos)
    name = t[pos + 46 : pos + 46 + fnl].decode("utf-8", "replace")
    extra = t[pos + 46 + fnl : pos + 46 + fnl + efl]
    comment = t[pos + 46 + fnl + efl : pos + 46 + fnl + efl + cl]
    if usize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
        # parse ZIP64 extra field 0x0001
        p = 0
        while p + 4 <= len(extra):
            hid, hlen = struct.unpack_from("<HH", extra, p)
            if hid == 0x0001:
                q = p + 4
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack_from("<Q", extra, q)[0]
                    q += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack_from("<Q", extra, q)[0]
                    q += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack_from("<Q", extra, q)[0]
                    q += 8
                break
            p += 4 + hlen
        pass
    entries.append(
        dict(name=name, method=method, flag=flag, crc=crc, csize=csize, usize=usize, lho=lho, vneed=vneed)
    )
    pos += 46 + fnl + efl + cl

print("CD entries parsed:", len(entries), "| declared total:", n_total)
print()

exts = collections.Counter(os.path.splitext(e["name"])[1].lower() for e in entries)
print("extensions:", exts.most_common())
print("methods:", collections.Counter(e["method"] for e in entries).most_common())
print("zip64 (vneed>=45):", sum(1 for e in entries if e["vneed"] >= 45))
print()

dirs = collections.Counter(os.path.dirname(e["name"]) for e in entries)
print("distinct directories:", len(dirs))
tops = collections.Counter(e["name"].split("/")[1] for e in entries if e["name"].count("/") >= 1)
print("top-level under CellBinDB/:", tops.most_common())
print()

suffix = collections.Counter()
for e in entries:
    n = os.path.basename(e["name"])
    if not n:
        continue
    for s in ("-instancemask.tif", "-mask.tif", "-img.tif"):
        if n.endswith(s):
            suffix[s] += 1
            break
    else:
        suffix["OTHER:" + n] += 1
print("file suffixes:", suffix.most_common(10))
print()

inst = [e for e in entries if e["name"].endswith("-instancemask.tif")]
sem = [e for e in entries if e["name"].endswith("-mask.tif")]
img = [e for e in entries if e["name"].endswith("-img.tif")]
print("counts: instance=%d semantic=%d img=%d" % (len(inst), len(sem), len(img)))
print()
print("instance mask usize: min=%d median=%d max=%d" % (
    min(e["usize"] for e in inst),
    sorted(e["usize"] for e in inst)[len(inst) // 2],
    max(e["usize"] for e in inst),
))
print("semantic mask usize: min=%d median=%d max=%d  (all distinct: %s)" % (
    min(e["usize"] for e in sem),
    sorted(e["usize"] for e in sem)[len(sem) // 2],
    max(e["usize"] for e in sem),
    sorted(set(e["usize"] for e in sem)),
))
print()

# --- pick 6 instance masks spread over the archive (and over source) ---
inst_sorted = sorted(inst, key=lambda e: e["lho"])
print("first 3 instance masks by local-header offset:")
for e in inst_sorted[:3]:
    print("   lho=%-11d csize=%-8d usize=%-8d %s" % (e["lho"], e["csize"], e["usize"], e["name"]))

import json

with open(r"cellseg-plan/audit\zip_cd.json", "w", encoding="utf-8") as f:
    json.dump(entries, f)
print()
print("wrote zip_cd.json with", len(entries), "entries")
