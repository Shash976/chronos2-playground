"""Remove from gifteval_pretrain_unused every series that repeats data GPTQ was fitted on.

make_unused_pretrain.py leaves out series by position. The source also holds copies of some
series under other IDs. This runs the original calibration code with a recorder in place of
the model, then drops each series that contains a recorded window, or a 64-value stretch of
one from the same dataset. Run it again to check: it must then remove 0 series.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/home/x-sgoel6/ba/tsfm-quantization/quantization/Selective Quantization")
SRC = Path("/home/x-sgoel6/ba/gifteval_pretrain")
OUT = Path("/home/x-sgoel6/ba/gifteval_pretrain_unused")
ANCHOR = 64

os.environ["PRETRAIN_DIR"] = str(SRC)
sys.path[:0] = [str(PROJECT), str(PROJECT / "wsp_int8/anvil")]
import build_gptq_pretrain as build  # noqa: E402  the original calibration code
from datasets import load_from_disk  # noqa: E402

manifest = PROJECT / "results/quant_weights/gptq-seq-pretrain-v1/manifest.json"
cal = json.loads(manifest.read_text())["meta"]["calibration"]


class Recorder:
    """Stands in for the model and keeps every window it is given."""

    def __init__(self):
        self.windows = []

    def probe_predict(self, handle, group, horizon, quantiles):
        self.windows += [np.asarray(w, np.float32).copy() for w in group]


# one dataset at a time would change the random sequence, so record all and label them after
recorder = Recorder()
fit, _, meta = build.make_calibration(recorder, None, cal["context_limit"],
                                      cal["windows_per_dataset"], cal["seed"])
assert meta["datasets"] == cal["datasets"], "the replay differs from the saved record"
fit()
whole = {(len(w), w.tobytes()) for w in recorder.windows}
lengths = sorted({n for n, _ in whole})
# a varied 64-value stretch of each window: finds the same data at another position
anchors = collections.defaultdict(list)
# the recorder receives the windows in the order of the record, so they can be labelled
labels = [d["dataset"] for d in meta["datasets"] for _ in range(d["windows_fit"])]
assert len(labels) == len(recorder.windows)
for label, w in zip(labels, recorder.windows):
    for start in range(max(1, len(w) - ANCHOR), -1, -ANCHOR):
        piece = w[start:start + ANCHOR]
        if len(piece) == ANCHOR and len(np.unique(piece[np.isfinite(piece)])) >= 16:
            anchors[label].append(piece.tobytes())
            break


def contexts(x, horizon):
    end = len(x) - horizon
    for _ in range(4):
        if end < 32:
            return
        yield x[max(0, end - 8192):end]
        end -= max(horizon, min(8192, end) // 2)


record = json.loads((OUT / "EXCLUDED.json").read_text())
removed = collections.Counter()
for folder in sorted(p.parent for p in OUT.glob("*/state.json")):
    name = folder.name
    ds = load_from_disk(str(folder))
    series = [np.asarray(r["target"], np.float32) for r in ds.with_format("numpy")]
    freq = str(ds[0]["freq"])
    bad = {i for i, x in enumerate(series)
           if any((len(c), c.tobytes()) in whole
                  for h in build.horizons(freq) for c in contexts(x, h))}
    # partial overlaps: search all series of the dataset at once
    blob = b"".join(x.tobytes() for x in series)
    ends = np.cumsum([4 * len(x) for x in series])
    for anchor in anchors[name]:
        at = blob.find(anchor)
        while at >= 0:
            i = int(np.searchsorted(ends, at, side="right"))
            if at % 4 == 0 and at + len(anchor) <= ends[i]:
                bad.add(i)
                at = blob.find(anchor, int(ends[i]))
            else:
                at = blob.find(anchor, at + 1)
    entry = record[name]
    entry["kept"] = len(series) - len(bad)
    entry["removed_as_copies"] = (entry["series"] - len(entry["used_for_gptq"])
                                  - entry["too_short"] - entry["kept"])
    print(f"{name}: {len(series)} series, {len(bad)} to remove", flush=True)
    if not bad:
        continue
    removed[name] = len(bad)
    keep = ds.select([i for i in range(len(series)) if i not in bad])
    tmp = OUT.parent / f".tmp_unused_{name}"
    keep.flatten_indices().save_to_disk(str(tmp))
    del ds, keep
    for old in folder.glob("*.arrow"):
        old.unlink()
    for new in tmp.iterdir():
        new.replace(folder / new.name)
    tmp.rmdir()

(OUT / "EXCLUDED.json").write_text(json.dumps(record, indent=1))
print("removed", sum(removed.values()), dict(removed))
print("series kept:", sum(v["kept"] for v in record.values()))
