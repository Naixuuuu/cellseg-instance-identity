"""Batch-fetch all CellBinDB "-instancemask.tif" members from the Zenodo zip.

Uses the central directory (zip_cd.json) for exact byte spans and HTTP range
requests, so we never download the 286 MB archive. Resumable: already-present
files are skipped, and every outcome is appended to a JSONL ledger.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import struct
import sys
import threading
import time
import urllib.request
import zlib

URL = "https://zenodo.org/api/records/14312044/files/CellBinDB.zip/content"
AUDIT = r"cellseg-plan/audit"
CD = os.path.join(AUDIT, "zip_cd.json")
OUT = os.path.join(AUDIT, "instances")
LEDGER = os.path.join(AUDIT, "fetch_ledger.jsonl")

_lock = threading.Lock()


def range_get(start: int, end: int, retries: int = 6) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(
                URL, headers={"Range": "bytes=%d-%d" % (start, end), "User-Agent": "audit"}
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            last = "short read %d != %d" % (len(data), end - start + 1)
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(1.0 + k)
    raise RuntimeError("range_get(%d,%d) failed: %s" % (start, end, last))


def fetch_member(e: dict) -> bytes:
    lho = e["lho"]
    lh = range_get(lho, lho + 29)
    (sig, ver, flag, method, mt, md, crc, cs, us, fnl, efl) = struct.unpack("<IHHHHHIIIHH", lh)
    if sig != 0x04034B50:
        raise RuntimeError("bad local header sig %s" % hex(sig))
    dstart = lho + 30 + fnl + efl
    raw = range_get(dstart, dstart + e["csize"] - 1)
    data = zlib.decompress(raw, -15) if method == 8 else raw
    if len(data) != e["usize"]:
        raise RuntimeError("size mismatch %d != %d" % (len(data), e["usize"]))
    return data


def safe_name(e: dict) -> str:
    parts = e["name"].split("/")
    stain = parts[1].replace("\u00d7", "x")
    return "%s__%s" % (stain, os.path.basename(e["name"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    entries = [
        e for e in json.load(open(CD, encoding="utf-8")) if e["name"].endswith("-instancemask.tif")
    ]
    entries.sort(key=lambda e: e["lho"])
    if a.limit:
        entries = entries[: a.limit]

    todo = []
    for e in entries:
        op = os.path.join(OUT, safe_name(e))
        if not (os.path.exists(op) and os.path.getsize(op) == e["usize"]):
            todo.append((e, op))

    print("total=%d  already_have=%d  todo=%d  workers=%d" % (len(entries), len(entries) - len(todo), len(todo), a.workers), flush=True)
    if not todo:
        print("nothing to do")
        return

    done = [0]
    failed = []

    def work(item):
        e, op = item
        try:
            data = fetch_member(e)
            tmp = op + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, op)
            rec = {"name": e["name"], "file": os.path.basename(op), "usize": e["usize"], "ok": True}
        except Exception as ex:  # noqa: BLE001
            rec = {"name": e["name"], "ok": False, "err": str(ex)}
            with _lock:
                failed.append(rec)
        with _lock:
            done[0] += 1
            if done[0] % 25 == 0 or done[0] == len(todo):
                print("  %d/%d  (failed=%d)" % (done[0], len(todo), len(failed)), flush=True)
            with open(LEDGER, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, todo))

    print("DONE  fetched=%d  failed=%d" % (len(todo) - len(failed), len(failed)), flush=True)
    if failed:
        print("first failures:")
        for f in failed[:10]:
            print("   ", f["name"], "->", f["err"])


if __name__ == "__main__":
    sys.exit(main())
