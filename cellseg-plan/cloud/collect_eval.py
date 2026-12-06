"""Collect every eval_*/summary.json into one table (and a CSV for the paper).

Run on any instance (the work dir is on the shared data disk):
    python collect_eval.py [--work /home/waas/cellseg/work]
"""
import argparse
import csv
import glob
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/waas/cellseg/work")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for d in sorted(glob.glob(os.path.join(args.work, "eval_*"))):
        p = os.path.join(d, "summary.json")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        m = s.get("macro", {})
        name = os.path.basename(d)                     # eval_<tag>_<split>
        body = name[len("eval_"):] if name.startswith("eval_") else name
        parts = body.rsplit("_", 1)
        tag, split = (parts[0], parts[1]) if len(parts) == 2 else (body, "?")
        cfg = tag.split("_")[0]                        # A5_s1025 -> A5
        rows.append({
            "run": name, "tag": tag, "cfg": cfg, "split": split,
            "n": s.get("n_tiles_scored"),
            "pq_corrected": m.get("pq_corrected"),
            "pq_pinned": m.get("pq_pinned"),
            "rq_corrected": m.get("rq_corrected"),
            "sq_corrected": m.get("sq_corrected"),
            "rq_pinned": m.get("rq_pinned"),
            "sq_pinned": m.get("sq_pinned"),
            "dice": m.get("dice"),
            "merge_corrected": m.get("merge_corrected"),
            "split_corrected": m.get("split_corrected"),
        })

    rows.sort(key=lambda r: (r["split"], r["cfg"]))
    hdr = ["run", "tag", "cfg", "split", "n", "pq_corrected", "pq_pinned", "rq_corrected",
           "sq_corrected", "rq_pinned", "sq_pinned", "dice",
           "merge_corrected", "split_corrected"]
    print("%-6s %-5s %4s %9s %9s %9s %9s %9s" %
          ("cfg", "split", "n", "PQ(corr)", "PQ(pin)", "RQ(corr)", "SQ(corr)", "Dice"))
    print("-" * 66)
    for r in rows:
        def f(k):
            v = r[k]
            return "   n/a  " if v is None else "%8.4f" % v
        print("%-6s %-5s %4s %s %s %s %s %s" %
              (r["cfg"], r["split"], r["n"], f("pq_corrected"), f("pq_pinned"),
               f("rq_corrected"), f("sq_corrected"), f("dice")))

    # per-config aggregate: mean +/- std over runs (seeds)
    print("\n%-6s %-5s %3s %10s" % ("cfg", "split", "n", "PQ(corr) mean+-sd"))
    print("-" * 42)
    for split in ("test", "val"):
        for cfg in sorted({r["cfg"] for r in rows}):
            vals = [r["pq_corrected"] for r in rows
                    if r["cfg"] == cfg and r["split"] == split and r["pq_corrected"] is not None]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            sd = (sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
            print("%-6s %-5s %3d   %.4f +- %.4f" % (cfg, split, len(vals), mean, sd))

    out = args.out or os.path.join(args.work, "eval_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\nwrote", out, "(%d rows)" % len(rows))


if __name__ == "__main__":
    main()
