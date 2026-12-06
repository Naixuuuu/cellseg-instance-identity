"""Debug: show raw local-header fields and DD resolution for the first entries."""
import struct

b = open(r"cellseg-plan/audit\zip_head.bin", "rb").read()
print("bytes:", len(b))
SIG_LH = b"PK\x03\x04"

pos = 0
for k in range(8):
    if b[pos : pos + 4] != SIG_LH:
        print("no LH at", pos, b[pos : pos + 4])
        break
    (sig, ver, flag, method, mt, md, crc, csize, usize, fnl, efl) = struct.unpack_from(
        "<IHHHHHIIIHH", b, pos
    )
    name = b[pos + 30 : pos + 30 + fnl].decode("utf-8", "replace")
    dstart = pos + 30 + fnl + efl
    print("--- entry %d @ %d" % (k, pos))
    print("    name=%s" % name)
    print("    ver=%d flag=0x%04x method=%d crc=%08x csize=%d usize=%d fnl=%d efl=%d" % (ver, flag, method, crc, csize, usize, fnl, efl))
    if fnl and efl:
        print("    extra hex:", b[pos + 30 + fnl : pos + 30 + fnl + efl].hex())
    print("    data_start=%d" % dstart)
    # scan the next 80 bytes after data_start+csize for a data descriptor signature
    probe = dstart + csize
    print("    probe@%d = %r" % (probe, b[probe : probe + 24]))
    print("    dstart bytes = %r" % (b[dstart : dstart + 8],))
    # try to find next LH/DD in a window
    win = b[probe : probe + 40]
    for sig, nm in ((SIG_LH, "LH"), (b"PK\x07\x08", "DD"), (b"PK\x01\x02", "CD")):
        print("      %s at %s" % (nm, [probe + i for i in range(len(win)) if win[i : i + 4] == sig][:3]))
    pos = probe + 16  # naive advance to keep the debug loop moving
