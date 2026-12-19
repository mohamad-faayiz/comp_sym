#!/usr/bin/env bash
# Runs all experiments: two queues in parallel on one GPU.
#   VN queue : VN-PointNet at 100%, 10%, 25%, 50% training data  (aligned training)
#   PN queue : PointNet aligned 100%, PointNet + SO(3) augmentation 100%, then 10%, 25%, 50%
# Every trained model is tested on aligned, y-rotated and SO(3)-rotated test shapes.
# Usage:  bash run_experiments.sh [EPOCHS] [TAG]
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}   # override with PYTHON=/path/to/python
EPOCHS=${1:-60}
TAG=${2:-final}
STEP=$(( EPOCHS / 4 > 0 ? EPOCHS / 4 : 1 ))
EVAL_EVERY=$(( EPOCHS / 6 > 0 ? EPOCHS / 6 : 1 ))
COMMON="--npoint 1024 --batch_size 16 --optimizer Adam --learning_rate 0.001 --epoch $EPOCHS --step_size $STEP --eval_every $EVAL_EVERY --seed 0"
mkdir -p log/partseg/$TAG
TIMES=log/partseg/$TAG/train_times.tsv

run() {  # model train_rot frac
  local model=$1 rot=$2 frac=$3
  local dir=$TAG/${model%_partseg}_${rot}_f${frac}
  if [ -f log/partseg/$dir/eval_so3.json ]; then echo "skip $dir (done)"; return; fi
  echo "[$(date +%H:%M)] train $dir"
  local t0=$(date +%s)
  $PY train_partseg.py --model $model --rot $rot --train_frac $frac --log_dir $dir $COMMON \
      > log/partseg/$TAG/$(basename $dir).train.out 2>&1 || { echo "FAILED train $dir"; return; }
  echo -e "$dir\t$model\t$rot\t$frac\t$(( $(date +%s) - t0 ))" >> $TIMES
  for trot in aligned y so3; do
    $PY test_partseg.py --model $model --rot $trot --num_point 1024 --log_dir $dir --seed 0 \
        > log/partseg/$TAG/$(basename $dir).test_$trot.out 2>&1 || echo "FAILED test $dir $trot"
  done
  echo "[$(date +%H:%M)] done  $dir: $(grep -h 'Inctance avg mIOU is' log/partseg/$TAG/$(basename $dir).test_*.out | awk '{print $NF}' | tr '\n' ' ')(aligned so3 y)"
}

vn_queue() {
  for f in 1.0 0.1 0.25 0.5; do run vn_pointnet_partseg aligned $f; done
}
pn_queue() {
  run pointnet_partseg aligned 1.0
  run pointnet_partseg so3 1.0
  for f in 0.1 0.25 0.5; do run pointnet_partseg aligned $f; done
}

vn_queue > log/partseg/$TAG/queue_vn.log 2>&1 &
pn_queue > log/partseg/$TAG/queue_pn.log 2>&1 &
wait
echo "ALL DONE $(date)"
