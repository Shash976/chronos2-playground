#!/bin/bash
# Compare the Mac with the laptop on three small configurations, then time long histories.
cd "$(dirname "$0")/.." || exit 1
PY=venvs/timesfm3/bin/python
$PY play.py eval -m timesfm3_original timesfm3_int8-io32 --configs lists/test3.csv --gpu --batch 8 --redo -o results/mac_test.csv || exit 1
$PY - <<'P'
import csv, time, numpy as np, play
key = lambda r: (r["model"], r["dataset"], r["term"])
old = {key(r): r for r in csv.DictReader(open("mac/expected_test3.csv"))}
new = {key(r): r for r in csv.DictReader(open("results/mac_test.csv"))}
d = max(abs(float(r[m]) / float(old[k][m]) - 1) for k, r in new.items() for m in ("MASE", "WQL"))
print(f"\nlargest difference from the laptop: {d:.1e}  ->", "OK" if d < 1e-3 else "TOO LARGE, do not start the run")
model = play.load_model("timesfm3", True, 8)
c = [np.cumsum(np.random.default_rng(i).normal(size=8640)).astype("float32") for i in range(24)]
model.predict(c[:8], 48); t = time.time(); model.predict(c, 48); s = 24 * 272 / (time.time() - t)
print(f"speed: {s:.0f} patches/s  ->  about {65e6 / s / 3600:.0f} h for each version on all 97")
P
