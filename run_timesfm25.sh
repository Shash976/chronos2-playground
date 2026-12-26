#!/bin/bash
# TimesFM 2.5 on all 97 GIFT-Eval configurations: INT8, then the original. Start it again after a
# stop: finished scores and finished pieces are skipped.
cd "$(dirname "$0")" || exit 1
run() { # model, list, batch
  for try in 1 2 3; do
    venvs/timesfm2.5/bin/python play.py eval -m "$1" --configs "lists/$2.csv" --gpu --batch "$3" \
      -o results/timesfm2.5_97.csv && return
    echo "$1 $2: try $try failed, $(date)"; sleep 20
  done
}
echo "start $(date)"
for m in timesfm2.5_int8 timesfm2.5_original; do
  run $m short_histories 32
  run $m long_histories 8
done
echo "end $(date), $(($(wc -l < results/timesfm2.5_97.csv) - 1)) of 194 scores"
