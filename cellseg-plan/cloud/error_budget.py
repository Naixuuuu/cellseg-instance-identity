"""Print the error budget (n_gt / n_pred / merge / split / RQ / SQ) for eval dirs.

    python error_budget.py A0_s1031 B0_s1031 A2_s1031
"""
import json
import os
import sys

WORK = "/home/waas/cellseg/work"
for tag in sys.argv[1:]:
    p = os.path.join(WORK, "eval_%s_test" % tag, "summary.json")
    if not os.path.exists(p):
        print("%-12s (no summary)" % tag)
        continue
    m = json.load(open(p))["macro"]
    print("%-12s n_gt=%6.1f n_pred=%6.1f tp=%5.1f merge=%5.1f split=%4.1f "
          "RQ=%.3f SQ=%.3f PQ=%.3f"
          % (tag, m["n_gt"], m["n_pred"], m["tp_corrected"], m["merge_corrected"],
             m["split_corrected"], m["rq_corrected"], m["sq_corrected"],
             m["pq_corrected"]))
