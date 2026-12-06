"""Independent, group-isolated train/val/test split.

Written as a cross-check for cellseg_data.split_manifest: same specification
(88 source groups, seed 20260919, 0.70/0.15/0.15, no group spans two splits),
implemented in ~50 lines so it can be audited by eye.

    python make_split.py --manifest manifest.json --out split.json
    -> writes manifest_split.json (records + "split") and split.json (summary+sha)
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

SEED = 20260919
RATIOS = (0.70, 0.15, 0.15)
NAMES = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        recs = json.load(f)

    by_group = defaultdict(list)
    for r in recs:
        by_group[r["source_group"]].append(r)

    groups = sorted(by_group)
    random.Random(args.seed).shuffle(groups)

    # ---- stratified round-robin over source groups -------------------------
    total = len(recs)
    # Groups are the unit of independence, so they are assigned, never split.
    # Within each stain, groups are taken largest-first and dealt along a
    # 70/15/15 pattern so that every stain appears in every split and the group
    # counts follow the ratio. Tile counts then deviate from the ratio because
    # group sizes are very unequal; the realised ratios are reported.
    by_stain = defaultdict(list)
    group_stain = {}
    for g, rs in by_group.items():
        stains_g = {r["stain"] for r in rs}
        if len(stains_g) != 1:
            raise SystemExit("group %r spans stains %s" % (g, sorted(stains_g)))
        group_stain[g] = stains_g.pop()
        by_stain[group_stain[g]].append(g)

    pattern = ["train"] * 14 + ["val"] * 3 + ["test"] * 3   # length 20 ~ 70/15/15
    rng = random.Random(args.seed)
    assign = {}
    for stain in sorted(by_stain):
        gs = sorted(by_stain[stain], key=lambda g: -len(by_group[g]))
        pat = list(pattern)
        rng.shuffle(pat)
        for i, g in enumerate(gs):
            assign[g] = pat[i % len(pat)]

    # repair: every stain must appear in val and test when it has >= 3 groups.
    # Move its smallest train group over; keep >= 2 train groups so the stain is
    # still trainable.
    for stain in sorted(by_stain):
        for target in ("val", "test"):
            if any(assign[g] == target for g in by_stain[stain]):
                continue
            movable = sorted((g for g in by_stain[stain] if assign[g] == "train"),
                             key=lambda g: len(by_group[g]))
            if len(movable) >= 2:
                assign[movable[0]] = target

    for r in recs:
        r["split"] = assign[r["source_group"]]

    # ---- report -----------------------------------------------------------
    counts = Counter(r["split"] for r in recs)
    gcount = Counter(assign.values())
    stains = {n: Counter(r["stain"] for r in recs if r["split"] == n) for n in NAMES}
    payload = {
        "seed": args.seed,
        "ratios": RATIOS,
        "counts": {n: counts[n] for n in NAMES},
        "actual_ratios": {n: round(counts[n] / total, 4) for n in NAMES},
        "groups": {n: gcount[n] for n in NAMES},
        "stain_counts": {n: dict(stains[n]) for n in NAMES},
        "n_tiles": total,
        "n_groups": len(groups),
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps({n: sorted(r["tile_id"] for r in recs if r["split"] == n)
                    for n in NAMES}, sort_keys=True).encode()).hexdigest()

    base = os.path.dirname(os.path.abspath(args.out))
    mpath = os.path.join(base, "manifest_split.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("tiles %d groups %d" % (total, len(groups)))
    for n in NAMES:
        print("  %-5s %4d tiles (%.3f)  %2d groups  %s"
              % (n, counts[n], counts[n] / total, gcount[n],
                 json.dumps(payload["stain_counts"][n], ensure_ascii=False)))
    print("sha256:", payload["sha256"])
    print("wrote:", mpath, "and", args.out)


if __name__ == "__main__":
    main()
