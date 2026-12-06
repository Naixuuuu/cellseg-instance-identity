#!/bin/bash
# Re-run inference + evaluation for existing checkpoints with the FIXED input
# normalisation (infer.py now applies the same ImageNet mean/std as training).
# No retraining: this only overwrites pred_<tag>_test / eval_<tag>_test.
set -u
cd /home/waas/cellseg/code/cellseg/train
PY=/root/miniconda3/envs/cellseg/bin/python
MAN=/home/waas/cellseg/work/manifest_split.json
for t in "$@"; do
  "$PY" infer.py --ckpt "/home/waas/cellseg/work/run_${t}/best.pth" --manifest "$MAN" \
      --split test --out "/home/waas/cellseg/work/pred_${t}_test" >/dev/null 2>&1
  "$PY" evaluate.py --pred-dir "/home/waas/cellseg/work/pred_${t}_test" --manifest "$MAN" \
      --split test --out "/home/waas/cellseg/work/eval_${t}_test" >/dev/null 2>&1
  "$PY" -c "import json;d=json.load(open('/home/waas/cellseg/work/eval_${t}_test/summary.json'));print('${t} PQ=%.4f' % d['macro']['pq_corrected'])"
done
