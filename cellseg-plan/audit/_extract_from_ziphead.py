"""Ad-hoc: sequentially walk the CellBinDB.zip local file headers, decompress
selected entries, and write them out. No central directory needed.

Zenodo serves with data descriptors enabled (general purpose flag bit 3), so
local headers carry csize/usize == 0; the true values live in the trailing data
descriptor (optional signature PK\x07\x08) + zero or one ZIP64 record. This walker
resolves the ambiguity by validating the next signature and backtracking.
"""
import os
import struct
import sys
import zlib

HEAD_PATH = r"cellseg-plan/audit\zip_head.bin"
TAIL_PATH = r"cellseg-plan/audit\zip_tail.bin"
OUT_DIR = r"cellseg-plan/audit\real_masks"

b = open(HEAD_PATH, "rb").read()
tail = os.path.getsize(TAIL_PATH) if os.path.exists(TAIL_PATH) else 0
total = 285956212

SIG_LH = b"PK\x03\x04"
SIG_DD = b"PK\x07\x08"
SIG_CD = b"PK\x01\x02"
SIG_EOCD = b"PK\x05\x06"
SIG_Z64EOCD = b"PK\x06\x06"

pos = 0
found = {}
while True:
    if pos + 30 > len(b):
        break
    if b[pos : pos + 4] != SIG_LH:
        nxt = b.find(SIG_LH, pos)
        if nxt < 0:
            break
        pos = nxt
    (sig, ver, flag, method, mt, md, crc, csize, usize, fnl, efl) = struct.unpack_from(
        "<IHHHHHIIIHH", b, pos
    )
    name = b[pos + 30 : pos + 30 + fnl].decode("utf-8", "replace")
    data_start = pos + 30 + fnl + efl

    if (flag & 0x08) == 0:
        step = data_start + csize
    else:
        step = None
        for nz in (False, True):
            base = data_start + csize
            if base + 4 <= len(b) and b[base : base + 4] == SIG_DD:
                d = base + 4
            else:
                d = base
            nxt = d + 12
            if nz:
                nxt += 8
            if nxt + 4 <= len(b) and b[nxt : nxt + 4] in (SIG_LH, SIG_CD, SIG_EOCD, SIG_Z64EOCD):
                step = nxt
                break
        if step is None:
            step = data_start + csize + 16
    found[name] = (pos, data_start, csize, usize, method, flag)
    pos = step

print("entries parsed from 8MB head:", len(found))
inst = [n for n in found if n.endswith("-instancemask.tif")]
sem = [n for n in found if n.endswith("-mask.tif")]
print("instance masks seen:", len(inst), "| semantic masks seen:", len(sem))
print()

os.makedirs(OUT_DIR, exist_ok=True)


def extract(name, outname):
    lpos, dstart, csize, usize, method, flag = found[name]
    raw = b[dstart : dstart + csize]
    if method == 8:
        data = zlib.decompress(raw, -15)
    else:
        data = raw
    assert len(data) == usize, (len(data), usize)
    op = os.path.join(OUT_DIR, outname)
    with open(op, "wb") as f:
        f.write(data)
    print("  wrote %-40s %d bytes (declared usize=%d)" % (outname, len(data), usize))
    return op


# 3 instance masks from different specimen families + their semantic counterparts
for nm in inst[:3]:
    base = nm.split("/")[-1].replace("-instancemask.tif", "")
    extract(nm, base + "-instancemask.tif")
    semname = nm.replace("-instancemask.tif", "-mask.tif")
    if semname in found:
        extract(semname, base + "-mask.tif")
print()
print("ALL instance mask names available in head:")
for n in inst:
    print("   ", n)
