#!/bin/bash
# Sweep the watershed seed spacing on VALIDATION (the protocol allows fixing one
# value once, shared by all methods). Test split is only for the final report.
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
for t in A0_s1031 A5_s1031; do
  for md in 1 2 3 4 5; do
    "$PY" evaluate.py --pred-dir "/home/waas/cellseg/work/pred_${t}_val" --manifest "$MAN" \
      --split val --out "/home/waas/cellseg/work/md${md}_${t}_val" --min-distance "$md" >/dev/null 2>&1
    "$PY" -c "import json;d=json.load(open('/home/waas/cellseg/work/md${md}_${t}_val/summary.json'));print('${t} md=${md} val PQ=%.4f RQ=%.4f' % (d['macro']['pq_corrected'], d['macro']['rq_corrected']))"
  done
done
