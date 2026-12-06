#!/bin/bash
# Full-fine-tuning run: train (encoder unfrozen, bs 4) + infer + evaluate.
set -u
TAG=$1; CFG=$2; SEED=$3
PY=/root/miniconda3/envs/cellseg/bin/python
ROOT=/home/waas/cellseg
MAN=$ROOT/work/manifest_split.json
cd $ROOT/code/cellseg/train
$PY train.py --cfg $CFG --seed $SEED --finetune-encoder --bs 4 --epochs 40 \
    --manifest $MAN --out $ROOT/work/run_$TAG --workers 6 >> $ROOT/logs/$TAG.log 2>&1
$PY infer.py --ckpt $ROOT/work/run_$TAG/best.pth --manifest $MAN --split test \
    --out $ROOT/work/pred_${TAG}_test >> $ROOT/logs/$TAG.log 2>&1
$PY evaluate.py --pred-dir $ROOT/work/pred_${TAG}_test --manifest $MAN --split test \
    --out $ROOT/work/eval_${TAG}_test >> $ROOT/logs/$TAG.log 2>&1
echo "DONE $TAG $(date)" >> $ROOT/logs/seeds.log
