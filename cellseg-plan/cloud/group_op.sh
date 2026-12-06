#!/bin/bash
# Inference-time grouping operator: over-segment (small min_distance) then merge
# adjacent regions using the module's pairwise same-instance probabilities.
# Threshold and seed spacing are chosen on VAL, then applied once to TEST.
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
CKPT=/home/waas/cellseg/work/run_A2FT_s1031/best.pth
W=/home/waas/cellseg/work
"$PY" infer.py --ckpt "$CKPT" --manifest "$MAN" --split val --out "$W/pred_A2FT_s1031_val" >/dev/null 2>&1
"$PY" infer.py --ckpt "$CKPT" --manifest "$MAN" --split test --out "$W/pred_A2FT_s1031_test" >/dev/null 2>&1
for md in 1 2; do
  for thr in 0 0.3 0.5 0.7; do
    "$PY" evaluate.py --pred-dir "$W/pred_A2FT_s1031_val" --manifest "$MAN" --split val \
      --out "$W/grp_val_${md}_${thr}" --min-distance "$md" --merge-thr "$thr" >/dev/null 2>&1
    "$PY" -c "import json;d=json.load(open('$W/grp_val_${md}_${thr}/summary.json'));print('md=${md} thr=${thr} val PQ=%.4f' % d['macro']['pq_corrected'])"
  done
done
