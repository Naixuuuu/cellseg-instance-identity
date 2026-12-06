#!/bin/bash
# Grouping operator on TEST: baseline (no merge) vs merge at the VAL-chosen
# threshold (0.95), for both the joint-partition and the pairwise model.
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
W=/home/waas/cellseg/work
for tag in A2FT_s1031 A0FT_s1031; do
  if [ ! -d "$W/pred_${tag}_test" ] || [ -z "$(ls -A "$W/pred_${tag}_test" 2>/dev/null)" ]; then
    "$PY" infer.py --ckpt "$W/run_${tag}/best.pth" --manifest "$MAN" --split test --out "$W/pred_${tag}_test" >/dev/null 2>&1
  fi
  # make sure the pair map exists (older predictions lack it)
  "$PY" -c "import numpy as np,glob,sys;sys.exit(0 if all('pair' in np.load(f).files for f in glob.glob('$W/pred_${tag}_test/*.npz')[:3]) else 1)" || \
    "$PY" infer.py --ckpt "$W/run_${tag}/best.pth" --manifest "$MAN" --split test --out "$W/pred_${tag}_test" >/dev/null 2>&1
  for thr in 0 0.95; do
    "$PY" evaluate.py --pred-dir "$W/pred_${tag}_test" --manifest "$MAN" --split test \
      --out "$W/grp_test_${tag}_${thr}" --min-distance 2 --merge-thr "$thr" >/dev/null 2>&1
    "$PY" -c "import json;d=json.load(open('$W/grp_test_${tag}_${thr}/summary.json'));m=d['macro'];print('${tag} thr=${thr} test PQ=%.4f n_pred=%.1f merge=%s' % (m['pq_corrected'], m['n_pred'], m['merge_corrected']))"
  done
done
