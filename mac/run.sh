#!/bin/bash
# TimesFM 3: three versions, first on the 41 smaller configurations, then on the other 56.
# caffeinate keeps the Mac awake. Start it again after a stop: finished work is skipped.
cd "$(dirname "$0")/.." || exit 1
for list in first41 other56; do
  caffeinate -is venvs/timesfm3/bin/python play.py eval -m timesfm3_original timesfm3_int8-io32 timesfm3_int8 \
    --configs lists/$list.csv --gpu --batch ${BATCH:-8} -o results/timesfm3_97.csv || exit 1
done
