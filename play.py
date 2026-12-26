"""Run Chronos-2, TimesFM 2.5, TimesFM 3 and compressed versions of them: forecast a series, or evaluate on GIFT-Eval.

This file stands alone. It needs only the GIFT-Eval data in data/ and the
packages in requirements.txt (Chronos-2) or requirements-timesfm*.txt. The dataset
splits and scores follow GIFT-Eval.

A model name is <family>_<variant>. Each family has its own Python in models.json, and
play.py starts it. One command takes models of one family only.

    python play.py list
    python play.py info -d ett1/H
    python play.py forecast -m chronos2_original chronos2_int8 -d m4_weekly --series 3
    python play.py forecast -m timesfm2.5_int4 --csv my.csv --column sales -H 24
    python play.py eval -m timesfm3_original timesfm3_int8 -d m4_weekly covid_deaths
    python play.py eval -m chronos2_int8 -d all
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from functools import cached_property
from pathlib import Path

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")  # hide library progress bars

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# All model and data locations are in models.json. A path that does not exist on this computer
# is replaced: the original model by its Hugging Face name, the data by the data/ folder here.
CONFIG_FILE = HERE / "models.json"
CONFIG = json.loads(CONFIG_FILE.read_text())
MODELS = CONFIG["models"]


def resolve(path):
    """A path from models.json; relative ones start at this folder."""
    return HERE / Path(path).expanduser()


def family_of(name):
    """timesfm2.5_int8 -> timesfm2.5"""
    return name.split("_", 1)[0]


def switch_python(family):
    """Run again with the Python that models.json names for this model family."""
    path = CONFIG.get("python", {}).get(family)
    if not path:
        return
    python = resolve(path)
    # compare the environments, not the files: every venv links to the same interpreter
    if python.exists() and python.parent.parent.resolve() != Path(sys.prefix).resolve():
        os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


DATA = resolve(CONFIG["data"])
if not DATA.is_dir():
    DATA = HERE / "data"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# ---- GIFT-Eval rules ----------------------------------------------------------------------
HORIZON = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60,
           "A": 6, "Q": 8}  # A and Q are not in GIFT-Eval; for --data folders
HORIZON_M4 = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
NEW_ALIAS = {"YE": "A", "QE": "Q", "ME": "M", "h": "H", "min": "T", "s": "S"}
TERMS = {"short": 1, "medium": 10, "long": 15}
# datasets that are also scored at medium and long horizons
LONG_DATASETS = """electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H
LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H
jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application
bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H""".split()
# on disk, but not among the benchmark's 97 configurations ("all" skips them)
NOT_IN_ALL = {"exchange_rate/D", "jena_weather"}


CUSTOM_DATA = False  # set by --data: medium and long are then allowed for every dataset


def dataset_names():
    return sorted(str(f.parent.relative_to(DATA.resolve()))
                  for f in DATA.resolve().rglob("state.json"))


class Dataset:
    """One GIFT-Eval dataset, split the way the benchmark splits it."""

    def __init__(self, name, term="short"):
        from datasets import load_from_disk
        from gluonts.dataset.common import ProcessDataEntry
        from gluonts.itertools import Map

        if not (DATA / name / "state.json").exists():
            raise SystemExit(f"no dataset {name!r}. See: python play.py list (to get the data, "
                             "see README.md)")
        self.name, self.term = name, term
        self.raw = load_from_disk(str(DATA / name)).with_format("numpy")
        first = self.raw[0]["target"]
        self.dims = first.shape[0] if first.ndim > 1 else 1
        self.freq = self.raw[0]["freq"]
        process = ProcessDataEntry(self.freq, one_dim_target=self.dims == 1)

        def prepare(entry):
            entry["start"] = entry["start"].item()
            return process(entry)

        self.entries = Map(prepare, self.raw)

    def series(self):
        """Every series, one variable at a time."""
        for entry in self.entries:
            if self.dims == 1:
                yield entry
                continue
            for i, values in enumerate(list(entry["target"])):
                yield {**entry, "target": values, "item_id": f"{entry['item_id']}_dim{i}"}

    @cached_property
    def horizon(self):
        from gluonts.time_feature import norm_freq_str
        from pandas.tseries.frequencies import to_offset

        freq = norm_freq_str(to_offset(self.freq).name)
        freq = NEW_ALIAS.get(freq, freq)
        table = HORIZON_M4 if "m4" in self.name else HORIZON
        return TERMS[self.term] * table[freq]

    @cached_property
    def windows(self):
        if "m4" in self.name:
            return 1
        # as in GIFT-Eval: from the shortest series (first variable if there are several)
        shortest = min(len(r["target"][0] if self.dims > 1 else r["target"]) for r in self.raw)
        return min(max(1, math.ceil(0.1 * shortest / self.horizon)), 20)

    @cached_property
    def fits(self):
        """Is every series longer than the test windows, so that some history is left?"""
        rows = self.raw["target"]
        shortest = min(len(v) for r in rows for v in (r if self.dims > 1 else [r]))
        return shortest > self.horizon * self.windows

    def test_data(self):
        from gluonts.dataset.split import split

        class Series:
            def __iter__(_):
                return self.series()

        _, template = split(Series(), offset=-self.horizon * self.windows)
        return template.generate_instances(prediction_length=self.horizon,
                                           windows=self.windows, distance=self.horizon)


# ---- the models ---------------------------------------------------------------------------
def round_weights(weight, bits):
    """Weight-only rounding to `bits` bits, symmetric, with 16-bit scales.

    8-bit: one scale per row, set by the largest value in the row.
    4-bit: one scale per group of 128 values in a row (per row if the row does not divide
    into groups), chosen from 26 clipping levels to give the least squared error.
    """
    import torch

    qmax = 2 ** (bits - 1) - 1
    rows, cols = weight.shape
    group = 128 if bits <= 5 and cols % 128 == 0 else cols
    w = weight.reshape(rows, cols // group, group)
    largest = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    scale = largest / qmax
    if bits <= 5:
        best = None
        for step in range(26):
            candidate = largest * round(0.5 + 0.02 * step, 4) / qmax
            rounded = torch.clamp(torch.round(w / candidate), -qmax, qmax) * candidate
            error = (rounded - w).pow(2).sum(-1, keepdim=True)
            if best is None:
                best, scale = error, candidate
            else:
                scale = torch.where(error < best, candidate, scale)
                best = torch.minimum(error, best)
    codes = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return (codes * scale.half().float()).reshape(rows, cols)


def pick_device(gpu):
    """cuda on an NVIDIA GPU, mps on a Mac, otherwise cpu."""
    import torch

    if not gpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise SystemExit("--gpu given, but PyTorch finds no GPU")


class Model:
    """One forecaster whose linear-layer weights are swapped between variants.

    Each family subclass sets self.module (the torch module) and defines _batch().
    """

    def __init__(self, family, gpu, batch):
        import torch

        self.torch, self.batch, self.family = torch, batch, family
        self.device = pick_device(gpu)
        original = MODELS[f"{family}_original"]
        local = resolve(original["path"])
        self._load(str(local) if local.is_dir() else original["hub_name"])
        self.layers = {n: m for n, m in self.module.named_modules()
                       if isinstance(m, torch.nn.Linear)}
        self.original = {n: m.weight.detach().cpu().clone() for n, m in self.layers.items()}

    def _weights(self, name):
        if name == f"{self.family}_original":
            return self.original
        spec = MODELS[name]
        if "round_bits" in spec:
            keep = tuple(spec.get("keep_32bit", []))  # layers whose names start with these
            return {k: round_weights(w, spec["round_bits"]) for k, w in self.original.items()
                    if not k.startswith(keep)}
        if "packed" in spec:
            import pack

            path = resolve(spec["packed"])
            if not path.exists():
                raise SystemExit(f"{name}: no file {path}. Make it: python pack.py chronos2_gptq {name}")
            return pack.read(str(path))[0]
        folder = resolve(spec["path"])
        if not (folder / "manifest.json").exists():
            raise SystemExit(f"{name}: no weights in {folder}. Check {CONFIG_FILE.name}")
        files = json.loads((folder / "manifest.json").read_text())["files"]
        return {k: self.torch.from_numpy(np.load(folder / f"{k}__b4.npy")) for k in files}

    def use(self, name):
        weights = self._weights(name)
        unknown = set(weights) - set(self.layers)
        if unknown:
            raise SystemExit(f"{name}: layers not in the model: {sorted(unknown)[:3]}")
        with self.torch.no_grad():
            for layer, module in self.layers.items():
                module.weight.copy_(weights.get(layer, self.original[layer]))

    def predict(self, contexts, horizon, progress="", saved=None):
        """contexts: list of 1-D arrays. Returns (series, horizon, quantile).

        saved: a folder for finished pieces. A run that stops continues from them.
        """
        out = []
        piece = max(1, 256 // self.batch) * self.batch if saved else max(1, len(contexts))
        for first in range(0, len(contexts), piece):
            file = saved / f"{first:07d}.npy" if saved else None
            if file and file.exists():
                out.extend(np.load(file))
                continue
            part = []
            for i in range(first, min(first + piece, len(contexts)), self.batch):
                chunk = [np.array(c, dtype=np.float32) for c in contexts[i:i + self.batch]]
                part.extend(self._batch(chunk, horizon))
                if progress and len(contexts) > self.batch and sys.stderr.isatty():
                    print(f"\r{progress} {len(out) + len(part)}/{len(contexts)}", end="",
                          file=sys.stderr)
            if file:
                saved.mkdir(parents=True, exist_ok=True)
                with open(file.with_suffix(".tmp"), "wb") as f:
                    np.save(f, np.stack(part))
                file.with_suffix(".tmp").replace(file)
            out.extend(part)
        if progress and len(contexts) > self.batch and sys.stderr.isatty():
            print("\r" + " " * 70 + "\r", end="", file=sys.stderr)
        return np.stack(out)


class Chronos2(Model):
    def _load(self, source):
        from chronos import BaseChronosPipeline

        self.pipe = BaseChronosPipeline.from_pretrained(
            source, device_map=self.device, dtype=self.torch.float32)
        self.module = self.pipe.model

    def _batch(self, contexts, horizon):
        quantiles, _ = self.pipe.predict_quantiles(
            [self.torch.from_numpy(c) for c in contexts], prediction_length=horizon,
            quantile_levels=QUANTILES, batch_size=self.batch)
        return [q[0].float().cpu().numpy() for q in quantiles]


class TimesFM25(Model):
    """TimesFM 2.5 with the settings of its GIFT-Eval run: flip invariance, non-negative
    output for non-negative input, and ordered quantiles."""

    def _load(self, source):
        import timesfm

        self.timesfm, self.compiled = timesfm, None
        self.pipe = timesfm.TimesFM_2p5_200M_torch.from_pretrained(source, torch_compile=False)
        self.module = self.pipe.model
        if self.device == "mps":  # the package itself looks only for an NVIDIA GPU
            self.module.device = self.torch.device("mps")
            self.module.to("mps")

    def predict(self, contexts, horizon, progress="", saved=None):
        # One context length for all series of a call: the longest one, within the model's
        # limit of 16384 steps for context and horizon. It takes patches of 32 and 128 steps.
        max_horizon = math.ceil(horizon / 128) * 128
        longest = min(max(len(c) for c in contexts), 16000)
        max_context = min(math.ceil(longest / 32) * 32, (16384 - max_horizon) // 32 * 32)
        want = (max(32, max_context), max_horizon)
        # the model pads each batch to this size, so do not make it larger than the work
        batch = min(self.batch, len(contexts))
        if (want, batch) != self.compiled:
            self.pipe.compile(self.timesfm.ForecastConfig(
                max_context=want[0], max_horizon=want[1], normalize_inputs=True,
                use_continuous_quantile_head=True, force_flip_invariance=True,
                infer_is_positive=True, fix_quantile_crossing=True,
                per_core_batch_size=batch))
            self.compiled = (want, batch)
        return super().predict(contexts, horizon, progress, saved)

    def _batch(self, contexts, horizon):
        _, quantiles = self.pipe.forecast(horizon=horizon, inputs=contexts)
        return list(quantiles[:, :, 1:])  # column 0 is the mean


class TimesFM3(Model):
    """TimesFM 3 with Google's benchmark settings, one variable at a time."""

    def _load(self, source):
        from timesfm3 import TimesFM3Evaluator

        self.pipe = TimesFM3Evaluator.from_pretrained(
            source, device=self.device, per_core_batch_size=self.batch)
        self.module = self.pipe.model.eval()

    def _batch(self, contexts, horizon):
        with self.torch.no_grad():
            outputs = self.pipe.predict_batch(contexts, horizon=horizon, univariate=True)
            return [np.asarray(o.quantiles, dtype=np.float32) for o in outputs]


FAMILIES = {"chronos2": Chronos2, "timesfm2.5": TimesFM25, "timesfm3": TimesFM3}


def load_model(family, gpu, batch):
    return FAMILIES[family](family, gpu, batch)


# ---- forecast one series ------------------------------------------------------------------
def read_csv(path, column):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    column = column or list(rows[0])[-1]
    if column not in rows[0]:
        raise SystemExit(f"no column {column!r}; the file has {list(rows[0])}")
    return np.array([float(r[column] or "nan") for r in rows], dtype=np.float32)


def score_window(q, truth, history, season):
    """MASE and weighted quantile loss for one window."""
    step = np.abs(history[season:] - history[:-season])
    scale = np.nanmean(step) if step.size else np.nan
    mase = np.nanmean(np.abs(q[:, 4] - truth)) / scale if scale > 0 else np.nan
    diff = truth[:, None] - q
    loss = 2 * np.maximum(np.array(QUANTILES) * diff, (np.array(QUANTILES) - 1) * diff)
    total = np.nansum(np.abs(truth))
    wql = np.nansum(loss.mean(-1)) / total if total > 0 else np.nan
    return mase, wql


def forecast(args):
    if args.csv:
        if not args.horizon:
            raise SystemExit("with --csv, give the number of steps: -H 24")
        values, horizon = read_csv(args.csv, args.column), args.horizon
        season, title = args.season, Path(args.csv).stem
        # without --test, forecast past the end of the file
        history = values[:-horizon] if args.test else values
        truth = values[-horizon:] if args.test else None
    else:
        from gluonts.time_feature import get_seasonality

        data = Dataset(args.dataset, args.term)
        horizon = args.horizon or data.horizon
        for i, entry in enumerate(data.series()):
            if i == args.series:
                break
        else:
            raise SystemExit(f"{args.dataset} has only {i + 1} series")
        values = np.asarray(entry["target"], dtype=np.float32)
        history, truth = values[:-horizon], values[-horizon:]
        season = get_seasonality(data.freq)
        title = f"{args.dataset} series {args.series}"
    if len(history) < 3:
        raise SystemExit("the series is too short for this horizon")

    model = load_model(args.family, args.gpu, args.batch)
    results = {}
    for name in args.models:
        model.use(name)
        results[name] = model.predict([history], horizon)[0]

    width = max(map(len, args.models)) + 2
    print(f"{title}: {len(history)} past steps, horizon {horizon}, {model.device}")
    if truth is not None:
        print(f"\n{'model':<{width}}{'MASE':>9}{'WQL':>9}")
        for name, q in results.items():
            mase, wql = score_window(q, truth, history, season)
            print(f"{name:<{width}}{mase:9.4f}{wql:9.4f}")

    RESULTS.mkdir(exist_ok=True)
    out = Path(args.out) if args.out else RESULTS / "forecast"
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "step", *[f"q{q}" for q in QUANTILES]])
        for name, q in results.items():
            writer.writerows([name, step + 1, *row] for step, row in enumerate(q.tolist()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = history[-5 * horizon:]
    future = np.arange(horizon)
    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(-len(shown), 0), shown, color="gray")
    if truth is not None:
        plt.plot(future, truth, color="black", label="truth")
    for name, q in results.items():
        line, = plt.plot(future, q[:, 4], label=name)
        if name == args.models[0]:
            plt.fill_between(future, q[:, 0], q[:, 8], color=line.get_color(), alpha=0.15,
                             label=f"{name} 10-90%")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=120)
    print(f"\nplot:    {out.with_suffix('.png').resolve()}")
    print(f"numbers: {out.with_suffix('.csv').resolve()}")


# ---- evaluate on whole datasets -----------------------------------------------------------
FIELDS = ["model", "dataset", "term", "device", "MASE", "WQL", "windows", "seconds"]


def saved_folder(name, dataset, term, device, batch):
    """Where the finished pieces of one unfinished score are kept."""
    spec = MODELS[name]
    files = [resolve(spec[k]) for k in ("path", "packed") if k in spec]
    version = json.dumps([spec, [f.stat().st_mtime for f in files if f.exists()]])
    code = hashlib.sha1(version.encode()).hexdigest()[:8]
    return (RESULTS / "unfinished"
            / f"{name}.{dataset.replace('/', '-')}.{term}.{device}.b{batch}.{code}")


def evaluate(args):
    from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
    from gluonts.model import evaluate_forecasts
    from gluonts.model.forecast import QuantileForecast
    from gluonts.time_feature import get_seasonality

    names = dataset_names()
    if args.configs:
        with open(args.configs, newline="") as f:
            jobs = [(r["dataset"], r["term"]) for r in csv.DictReader(f)]
        unknown = {d for d, _ in jobs} - set(names)
        if unknown:
            raise SystemExit(f"no dataset {sorted(unknown)}. See: python play.py list")
    elif args.datasets == ["all"]:
        jobs = [(d, t) for d in names if d not in NOT_IN_ALL
                for t in TERMS if t == "short" or (d in LONG_DATASETS and not CUSTOM_DATA)]
    else:
        unknown = set(args.datasets) - set(names)
        if unknown:
            raise SystemExit(f"no dataset {sorted(unknown)}. See: python play.py list")
        jobs = [(d, t) for d in args.datasets for t in args.term
                if t == "short" or d in LONG_DATASETS or CUSTOM_DATA]
    if CUSTOM_DATA:
        jobs = [(d, t) for d, t in jobs if t == "short" or Dataset(d, t).fits]
    if not jobs:
        raise SystemExit("no dataset has these terms (short series, or short term only)")

    RESULTS.mkdir(exist_ok=True)
    name = f"scores_{DATA.name}.csv" if CUSTOM_DATA else "scores.csv"
    table = Path(args.out) if args.out else RESULTS / name
    done = {}
    if table.exists():
        with open(table, newline="") as f:
            done = {(r["model"], r["dataset"], r["term"], r["device"]): r
                    for r in csv.DictReader(f)}

    device = pick_device(args.gpu)
    width = max(map(len, args.models)) + 2
    original = f"{args.family}_original"
    model = None
    metrics = [MASE(), MeanWeightedSumQuantileLoss(quantile_levels=QUANTILES)]
    mase_key, wql_key = [m().name for m in metrics]
    print(f"{len(jobs)} dataset configurations, {len(args.models)} models, {device}\n")
    print(f"{'dataset':<34}{'term':<8}{'model':<{width}}{'MASE':>9}{'WQL':>9}{'windows':>9}{'sec':>7}")

    for dataset, term in jobs:
        data = test = None
        for name in args.models:
            key = (name, dataset, term, device)
            row = done.get(key)
            if row is None or args.redo:
                if model is None:
                    model = load_model(args.family, args.gpu, args.batch)
                if data is None:
                    data = Dataset(dataset, term)
                    test = data.test_data()
                start = time.time()
                model.use(name)
                inputs = list(test.input)
                saved = saved_folder(name, dataset, term, device, args.batch)
                if args.redo and saved.exists():
                    shutil.rmtree(saved)
                quantiles = model.predict([e["target"] for e in inputs], data.horizon,
                                          progress=f"{dataset}/{term} {name}", saved=saved)
                forecasts = [
                    QuantileForecast(q.T, forecast_keys=[str(x) for x in QUANTILES],
                                     start_date=e["start"] + len(e["target"]),
                                     item_id=str(e.get("item_id", i)))
                    for i, (e, q) in enumerate(zip(inputs, quantiles))
                ]
                scores = evaluate_forecasts(
                    forecasts=forecasts, test_data=test, metrics=metrics, axis=None,
                    batch_size=1024, mask_invalid_label=True, allow_nan_forecast=False,
                    seasonality=get_seasonality(data.freq))
                row = dict(zip(FIELDS, [
                    name, dataset, term, device, float(scores[mase_key].iloc[0]),
                    float(scores[wql_key].iloc[0]), len(inputs), round(time.time() - start, 1)]))
                new = not table.exists() or table.stat().st_size == 0
                with open(table, "a", newline="") as f:
                    writer = csv.DictWriter(f, FIELDS)
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
                shutil.rmtree(saved, ignore_errors=True)
                done[key] = row
            print(f"{dataset:<34}{term:<8}{name:<{width}}{float(row['MASE']):9.4f}"
                  f"{float(row['WQL']):9.4f}{row['windows']:>9}{float(row['seconds']):7.0f}",
                  flush=True)

    if original in args.models and len(args.models) > 1:
        print(f"\nchange from {original} over {len(jobs)} configurations (+ is worse)")
        print(f"{'model':<{width}}{'mean MASE':>11}{'mean WQL':>11}{'within 1% on both':>20}")
        for name in args.models:
            if name == original:
                continue
            change = np.array([
                [float(done[(name, d, t, device)][m]) / float(done[(original, d, t, device)][m])
                 - 1 for m in ("MASE", "WQL")] for d, t in jobs])
            good = int((change <= 0.01).all(axis=1).sum())
            print(f"{name:<{width}}{change[:, 0].mean():>+11.2%}{change[:, 1].mean():>+11.2%}"
                  f"{f'{good}/{len(jobs)}':>20}")
    print(f"\nsaved to {table.resolve()}")


def show_info(args):
    names = args.datasets
    if not names or names == ["all"]:
        names = dataset_names()
    notes = DATA / "SIMILAR.json"  # optional: a note for each dataset of a --data folder
    notes = json.loads(notes.read_text()) if notes.exists() else {}
    for name in names:
        data = Dataset(name)
        rows = list(data.raw["target"])
        lengths = [len(v) for r in rows for v in (r if data.dims > 1 else [r])]
        print(f"{name}: frequency {data.freq}, {len(lengths)} series"
              + (f" ({len(rows)} x {data.dims} variables)" if data.dims > 1 else "")
              + f", length {min(lengths)} to {max(lengths)}")
        if name in notes:
            print(f"  {notes[name]['note']}")
        print(f"  {'term':<8}{'horizon':>8}{'windows':>9}{'forecasts':>11}")
        for term in TERMS:
            if term != "short" and name not in LONG_DATASETS and not CUSTOM_DATA:
                continue
            data = Dataset(name, term)
            if CUSTOM_DATA and not data.fits:
                continue
            print(f"  {term:<8}{data.horizon:>8}{data.windows:>9}"
                  f"{data.windows * len(lengths):>11}")


def show_list(_):
    print(f"models (from {CONFIG_FILE}):")
    for name, spec in MODELS.items():
        print(f"  {name:<30}{spec.get('about', '')}")
        if "path" in spec:
            missing = "" if resolve(spec["path"]).is_dir() else "   (not on this computer)"
            print(f"  {'':<30}{spec['path']}{missing}")
        if "packed" in spec:
            file = resolve(spec["packed"])
            size = f"   ({file.stat().st_size / 1e6:.1f} MB)" if file.exists() else "   (not made yet)"
            print(f"  {'':<30}{spec['packed']}{size}")
    print(f"\ndataset folder shown below: {DATA}")
    others = [n for n in CONFIG.get("folders", {}) if not CUSTOM_DATA or resolve(CONFIG["folders"][n]) != DATA]
    if others:
        print("other folders: " + ", ".join(f"list --data {n}" for n in others))
    if not dataset_names():
        print("\nno datasets in data/ yet: see README.md")
        return
    print("\ndatasets (* = has medium term, + = has long term; all have short):")
    for name in dataset_names():
        marks = ""
        for term, mark in (("medium", "*"), ("long", "+")):
            if CUSTOM_DATA:  # any dataset whose series are long enough
                has = Dataset(name, term).fits
            else:
                has = name in LONG_DATASETS
            marks += mark if has else " "
        print(f"  {marks}  {name}")

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    folder = argparse.ArgumentParser(add_help=False)
    folder.add_argument("--data", help="another folder of datasets (default: GIFT-Eval): a path, "
                                       "or a name under 'folders' in models.json")
    commands.add_parser("list", parents=[folder],
                        help="show models and datasets").set_defaults(run=show_list)

    info = commands.add_parser("info", parents=[folder], help="series, lengths and horizons of datasets")
    info.add_argument("-d", "--datasets", nargs="+", help="default: all")
    info.set_defaults(run=show_info)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("-m", "--models", nargs="+", choices=MODELS, default=["chronos2_original"],
                        metavar="MODEL", help="see: python play.py list")
    shared.add_argument("--gpu", action="store_true", help="use the GPU (default: CPU)")
    shared.add_argument("--batch", type=int, default=128, help="lower this if memory runs out")
    shared.add_argument("-o", "--out", help="output file")

    one = commands.add_parser("forecast", parents=[shared, folder], help="forecast one series")
    source = one.add_mutually_exclusive_group(required=True)
    source.add_argument("-d", "--dataset")
    source.add_argument("--csv", help="your own file with a header row")
    one.add_argument("--series", type=int, default=0, help="which series of the dataset")
    one.add_argument("--term", choices=TERMS, default="short")
    one.add_argument("-H", "--horizon", type=int, help="steps to forecast")
    one.add_argument("--column", help="CSV column (default: last)")
    one.add_argument("--test", action="store_true",
                     help="CSV: hold out the last H steps and score them")
    one.add_argument("--season", type=int, default=1, help="CSV: season length for MASE")
    one.set_defaults(run=forecast)

    many = commands.add_parser("eval", parents=[shared, folder], help="score on whole datasets")
    which = many.add_mutually_exclusive_group(required=True)
    which.add_argument("-d", "--datasets", nargs="+", help="names, or: all")
    which.add_argument("--configs", help="CSV file with the columns dataset and term, done in that order")
    many.add_argument("--term", nargs="+", choices=TERMS, default=["short"])
    many.add_argument("--redo", action="store_true", help="ignore saved scores")
    many.set_defaults(run=evaluate)

    args = parser.parse_args()
    if getattr(args, "models", None):
        args.models = list(dict.fromkeys(args.models))
        families = sorted({family_of(m) for m in args.models})
        if len(families) > 1:
            raise SystemExit(f"one command takes one model family, not {', '.join(families)}: "
                             "run it once for each (eval adds to the same scores file)")
        args.family = families[0]
        if not args.gpu:  # TimesFM 2.5 takes a GPU by itself if it can see one
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        switch_python(args.family)
    elif importlib.util.find_spec("datasets") is None:
        switch_python("chronos2")
    if args.data:
        global DATA, CUSTOM_DATA
        chosen = CONFIG.get("folders", {}).get(args.data, args.data)
        DATA, CUSTOM_DATA = Path(chosen).expanduser().resolve(), True
        if not DATA.is_dir():
            raise SystemExit(f"no folder {DATA}")
    args.run(args)


if __name__ == "__main__":
    main()
