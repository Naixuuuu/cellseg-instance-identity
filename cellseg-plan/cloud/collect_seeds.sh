#!/bin/bash
set -u
PY=/root/miniconda3/envs/cellseg/bin/python
"$PY" /home/waas/cellseg/cloud/collect_eval.py >/dev/null
for t in A0_s1031 A0_s1032 A0_s1033 A0_s1034 A0_s1035 A0_s1036 \
         A2_s1031 A2_s1032 A2_s1033 A2_s1034 A2_s1035 A2_s1036; do
  grep "^eval_${t}_test," /home/waas/cellseg/work/eval_summary.csv | cut -d, -f2,6 || echo "${t},MISSING"
done
