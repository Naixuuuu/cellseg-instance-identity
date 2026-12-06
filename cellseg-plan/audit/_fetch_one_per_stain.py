"""Fetch one instance mask per stain folder (for cell-vs-nucleus size comparison)."""
import json
import os
import sys

sys.path.insert(0, r"cellseg-plan/audit")
import importlib.util

spec = importlib.util.spec_from_file_location(
    "fz", r"cellseg-plan/audit\fetch_zip_members.py"
)
fz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fz)

CD = r"cellseg-plan/audit\zip_cd.json"
entries = json.load(open(CD, encoding="utf-8"))

by_stain = {}
for e in entries:
    parts = e["name"].split("/")
    if len(parts) >= 3 and parts[0] == "CellBinDB" and e["name"].endswith("-instancemask.tif"):
        by_stain.setdefault(parts[1], []).append(e)

for stain, lst in sorted(by_stain.items()):
    print("=== %s : %d instance masks" % (stain, len(lst)))
    # take one from the middle of the stain directory listing
    pick = lst[len(lst) // 2]
    fn = os.path.basename(pick["name"])
    try:
        data = fz.fetch_member(pick)
    except Exception as ex:  # noqa: BLE001
        print("   FAIL %s -> %s" % (fn, ex))
        continue
    op = os.path.join(fz.OUT, fn)
    with open(op, "wb") as f:
        f.write(data)
    print("   OK %-62s %d B" % (fn, len(data)))
