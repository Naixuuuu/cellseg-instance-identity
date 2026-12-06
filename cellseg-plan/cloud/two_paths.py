"""Print corrected-vs-pinned PQ for several eval dirs (paper's central table)."""
import json
import os
import sys

WORK = "/home/waas/cellseg/work"
for tag in sys.argv[1:]:
    p = os.path.join(WORK, tag, "summary.json")
    if not os.path.exists(p):
        print("%-18s (no summary)" % tag)
        continue
    m = json.load(open(p))["macro"]
    c = m.get("pq_corrected") or 0.0
    q = m.get("pq_pinned") or 0.0
    print("%-18s corrected=%.4f pinned=%.4f delta=%+.4f | RQ %.3f -> %.3f | dice %.3f"
          % (tag, c, q, c - q, m.get("rq_corrected") or 0, m.get("rq_pinned") or 0,
             m.get("dice") or 0))
