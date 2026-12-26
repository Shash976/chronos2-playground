"""Copy the GiftEvalPretrain series that did not shape the GPTQ weights.

Replays the calibration sampling (seed, order and window rule of build_gptq_pretrain.py),
checks it against the record saved with the weights, then writes every series that gave no
window to the fit. Series held out by the calibration count as unused.

    python make_unused_pretrain.py SOURCE_DIR GPTQ_MANIFEST OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Sequence, Value, load_from_disk

MIN_WINDOW = 32
HOLDOUT_EVERY = 4


def held_out(i, n):
    return n >= HOLDOUT_EVERY and i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


def horizons(freq):
    f = freq.upper().lstrip("0123456789").split("-")[0]
    if f.startswith(("A", "Y")):
        return [6]
    if f.startswith("Q"):
        return [8]
    if f.startswith("M") and not f.startswith("MIN"):
        return [18]
    if f.startswith("W"):
        return [8]
    if f.startswith(("D", "B")):
        return [30]
    return [48, 480, 720]


def windows(entries, horizon, n_windows, max_context, rng, keep):
    """As build_gptq.windows_from_series, but returns (series index, window length)."""
    levels = [[] for _ in range(4)]
    for idx, series in enumerate(entries):
        if not keep(idx):
            continue
        end = len(series) - horizon
        for level in levels:
            if end < MIN_WINDOW:
                break
            level.append((idx, end))
            end -= max(horizon, min(max_context, end) // 2)
    out = []
    for level in levels:
        for j in rng.permutation(len(level)):
            idx, end = level[int(j)]
            w = entries[idx][max(0, end - max_context):end]
            if np.isnan(w).all():
                continue
            out.append((idx, len(w)))
            if len(out) == n_windows:
                return out
    return out


def main():
    source, manifest, out = map(Path, sys.argv[1:4])
    if (out / "EXCLUDED.json").exists():  # a finished copy; an unfinished one is overwritten
        raise SystemExit(f"{out} already exists")
    cal = json.loads(manifest.read_text())["meta"]["calibration"]
    want = {(d["dataset"], d["horizon"]): d for d in cal["datasets"]}
    folders = json.loads((source / "SUBSET.json").read_text())["folders"]
    rng = np.random.default_rng(cal["seed"])
    used, checked, bad = {}, set(), []

    # pass 1: replay the sampling and check all of it before anything is written
    for name in folders:
        ds = load_from_disk(str(source / name))
        picked = sorted(int(i) for i in rng.permutation(len(ds))[:cal["max_series_per_folder"]])
        rows = ds.select(picked)
        entries, where = [], []
        for r, t in zip(picked, rows["target"]):
            a = np.asarray(t, dtype=np.float32)
            for d, x in enumerate(a if a.ndim == 2 else [a]):
                entries.append(x)
                where.append((r, d))
        n, total = len(entries), cal["windows_per_dataset"]
        used[name] = set()
        for h in horizons(str(rows[0]["freq"])):
            n_hold = total // HOLDOUT_EVERY if n >= HOLDOUT_EVERY else 0
            fit = windows(entries, h, total - n_hold, cal["context_limit"], rng,
                          lambda i: not held_out(i, n))
            held = windows(entries, h, n_hold, cal["context_limit"], rng,
                           lambda i: held_out(i, n)) if n_hold else []
            if not fit:
                continue
            used[name] |= {where[i] for i, _ in fit}
            lengths = [length for _, length in fit + held]
            got = {"windows_fit": len(fit), "windows_holdout": len(held),
                   "points_fit": sum(length for _, length in fit),
                   "context_min": min(lengths), "context_max": max(lengths)}
            ref = want.get((name, h))
            if ref is None or any(ref[k] != v for k, v in got.items()):
                bad.append((name, h, got))
            checked.add((name, h))
    if bad or checked != set(want):
        raise SystemExit(f"replay differs from the manifest: {bad[:3]} "
                         f"missing {sorted(set(want) - checked)[:3]}")
    print(f"replay matches the manifest for all {len(checked)} dataset-horizon pairs")

    # pass 2: write the series that were not used, one variable per row
    out.mkdir(parents=True, exist_ok=True)
    record, empty, total_kept = {}, [], 0
    for name in folders:
        ds = load_from_disk(str(source / name))
        kept = {"item_id": [], "start": [], "freq": [], "target": []}
        n_all = short = 0
        for r, row in enumerate(ds.with_format("numpy")):
            target = row["target"]
            multi = target.dtype == object or target.ndim > 1
            for d, x in enumerate(target if multi else [target]):
                n_all += 1
                if (name in used) and (r, d) in used[name]:
                    continue
                x = np.asarray(x, dtype=np.float32)
                h = horizons(str(row["freq"]))[0]
                if len(x) < h + MIN_WINDOW or np.isfinite(x[:-h]).sum() < 2:
                    short += 1
                    continue
                kept["item_id"].append(f"{row['item_id']}_dim{d}" if multi else str(row["item_id"]))
                kept["start"].append(row["start"])
                kept["freq"].append(str(row["freq"]))
                kept["target"].append(x)
        record[name] = {"series": n_all, "used_for_gptq": sorted(used[name]), "too_short": short,
                        "kept": len(kept["target"])}
        if not kept["target"]:
            empty.append(name)
            continue
        features = Features({"item_id": Value("string"), "start": ds.features["start"],
                             "freq": Value("string"), "target": Sequence(Value("float32"))})
        Dataset.from_dict(kept, features=features).save_to_disk(str(out / name))
        total_kept += len(kept["target"])
        print(f"{name:<34}{n_all:>8} series{len(used[name]):>5} used{short:>8} too short"
              f"{len(kept['target']):>8} kept")
    (out / "EXCLUDED.json").write_text(json.dumps(record, indent=1))
    print(f"\n{total_kept} series in {len(record) - len(empty)} datasets; nothing left in {empty}")


if __name__ == "__main__":
    main()
