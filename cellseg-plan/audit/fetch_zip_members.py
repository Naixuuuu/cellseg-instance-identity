"""Fetch selected members out of the remote CellBinDB.zip using HTTP byte ranges.

Uses the central directory dump (zip_cd.json) to resolve each member's exact
byte span: read the local header at its offset, skip name+extra, then read
csize compressed bytes straight out of the range request.

Usage:
  python fetch_zip_members.py --list instance --n 5
  python fetch_zip_members.py --name-substr <substr> [...]
"""
import argparse
import json
import os
import struct
import sys
import urllib.request
import zlib

URL = "https://zenodo.org/api/records/14312044/files/CellBinDB.zip/content"
CD = r"cellseg-plan/audit\zip_cd.json"
OUT = r"cellseg-plan/audit\real_masks"

os.makedirs(OUT, exist_ok=True)


def range_get(start, end, retries=4):
    """Inclusive byte range [start, end]."""
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(
                URL, headers={"Range": "bytes=%d-%d" % (start, end), "User-Agent": "audit"}
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            last = "short read %d != %d" % (len(data), end - start + 1)
        except Exception as e:  # noqa: BLE001
            last = repr(e)
    raise RuntimeError("range_get failed: %s" % last)


def fetch_member(e):
    lho = e["lho"]
    lh = range_get(lho, lho + 29)
    (sig, ver, flag, method, mt, md, crc, cs, us, fnl, efl) = struct.unpack("<IHHHHHIIIHH", lh)
    assert sig == 0x04034B50, hex(sig)
    dstart = lho + 30 + fnl + efl
    raw = range_get(dstart, dstart + e["csize"] - 1)
    if method == 8:
        data = zlib.decompress(raw, -15)
    else:
        data = raw
    if len(data) != e["usize"]:
        raise RuntimeError("size mismatch %d != %d" % (len(data), e["usize"]))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name-substr", action="append", default=[])
    ap.add_argument("--list", choices=["instance", "semantic", "img"], default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--spread", action="store_true", help="pick entries spread across the archive")
    a = ap.parse_args()

    entries = json.load(open(CD, encoding="utf-8"))
    suffix = {"instance": "-instancemask.tif", "semantic": "-mask.tif", "img": "-img.tif"}

    picked = []
    if a.list:
        cand = [e for e in entries if e["name"].endswith(suffix[a.list])]
        cand.sort(key=lambda e: e["lho"])
        if a.spread and len(cand) > a.n:
            idx = [round(i * (len(cand) - 1) / (a.n - 1)) for i in range(a.n)]
            picked = [cand[i] for i in idx]
        else:
            picked = cand[: a.n]
    for s in a.name_substr:
        picked += [e for e in entries if s in e["name"] and e["name"].endswith(".tif")]

    seen = set()
    for e in picked:
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        fn = os.path.basename(e["name"])
        try:
            data = fetch_member(e)
        except Exception as ex:  # noqa: BLE001
            print("FAIL %s -> %s" % (fn, ex))
            continue
        op = os.path.join(OUT, fn)
        with open(op, "wb") as f:
            f.write(data)
        print("OK  %-9d B  %s" % (len(data), fn))


if __name__ == "__main__":
    main()
