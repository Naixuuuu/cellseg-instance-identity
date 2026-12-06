"""Per-stain PQ breakdown for one or more eval_* directories.

    python per_stain.py eval_A6_test eval_A6_s1025_test
"""
import collections
import csv
import os
import sys


def main() -> None:
    for d in sys.argv[1:]:
        p = os.path.join(d, "per_image.csv")
        if not os.path.exists(p):
            print("%s: no per_image.csv" % d)
            continue
        agg = collections.defaultdict(list)
        with open(p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    agg[r["stain"]].append(float(r["pq_corrected"]))
                except (TypeError, ValueError):
                    continue
        print(d)
        for k in sorted(agg):
            v = agg[k]
            print("  %-18s n=%3d  PQ=%.4f" % (k, len(v), sum(v) / len(v)))


if __name__ == "__main__":
    main()
