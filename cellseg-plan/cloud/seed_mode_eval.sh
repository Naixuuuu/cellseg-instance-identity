#!/bin/bash
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
for t in A0_s1031 A0_s1032 A0_s1033 A5_s1031 A5_s1032 A5_s1033; do
  "$PY" evaluate.py --pred-dir "/home/waas/cellseg/work/pred_${t}_test" --manifest "$MAN" \
     --split test --out "/home/waas/cellseg/work/evalb_${t}_test" --seed-mode boundary >/dev/null 2>&1
  "$PY" -c "import json;d=json.load(open('/home/waas/cellseg/work/evalb_${t}_test/summary.json'));print('${t} boundary-seed PQ=%.4f' % (d['macro']['pq_corrected'] or -1))"
done
