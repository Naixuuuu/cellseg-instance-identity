"""Paired seed analysis of eval_summary.csv.

Seeds are paired: A5_s1025 is compared with A0_s1025, etc. The default run
without a `_s<seed>` suffix is seed 1024. Reports mean paired difference, sd and
a 95% t-interval (df = n-1). With n=3 the interval is wide on purpose -- that is
the honest picture, not a bug.

    python analyze_pairs.py --csv /home/waas/cellseg/work/eval_summary.csv --ref A0
"""
import argparse
import csv
import os
from collections import defaultdict

# two-sided 95% t quantiles for df = 1..10
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
       6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def seed_of(tag: str) -> str:
    return tag.split("_s")[1] if "_s" in tag else "1024"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/home/waas/cellseg/work/eval_summary.csv")
    ap.add_argument("--ref", default="A0")
    ap.add_argument("--metric", default="pq_corrected")
    args = ap.parse_args()

    with open(args.csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # (cfg, split, seed) -> value
    table = {}
    for r in rows:
        try:
            v = float(r[args.metric])
        except (TypeError, ValueError):
            continue
        table[(r["cfg"], r["split"], seed_of(r.get("tag", "")))] = v

    for split in ("test", "val"):
        print("=== %s (%s) ===" % (split, args.metric))
        seeds_ref = {s: v for (c, sp, s), v in table.items() if c == args.ref and sp == split}
        print("reference %s: %s (n=%d)" % (args.ref, 
              ", ".join("%s=%.4f" % (s, v) for s, v in sorted(seeds_ref.items())), len(seeds_ref)))
        print("%-6s %-3s %10s %10s %18s" % ("cfg", "n", "mean diff", "sd", "95% CI (paired)"))
        for cfg in sorted({c for (c, sp, s) in table if sp == split}):
            diffs = []
            for s, v0 in seeds_ref.items():
                v = table.get((cfg, split, s))
                if v is not None:
                    diffs.append(v - v0)
            if not diffs:
                continue
            n = len(diffs)
            mean = sum(diffs) / n
            sd = (sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1)) ** 0.5
            half = T95.get(n - 1, 1.96) * sd / (n ** 0.5) if n > 1 else float("nan")
            print("%-6s %-3d %10.4f %10.4f   [%+.4f, %+.4f]" % (cfg, n, mean, sd, mean - half, mean + half))
        print()


if __name__ == "__main__":
    main()
