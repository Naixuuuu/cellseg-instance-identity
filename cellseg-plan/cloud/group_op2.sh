#!/bin/bash
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
W=/home/waas/cellseg/work
for thr in 0.80 0.90 0.95 0.99; do
  "$PY" evaluate.py --pred-dir "$W/pred_A2FT_s1031_val" --manifest "$MAN" --split val \
    --out "$W/grp2_val_${thr}" --min-distance 2 --merge-thr "$thr" >/dev/null 2>&1
  "$PY" -c "import json;d=json.load(open('$W/grp2_val_${thr}/summary.json'));m=d['macro'];print('thr=${thr} PQ=%.4f n_pred=%.1f' % (m['pq_corrected'], m['n_pred']))"
done
