# Time-series model playground

Run [Chronos-2](https://huggingface.co/amazon/chronos-2),
[TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch),
[TimesFM 3](https://huggingface.co/google/timesfm-3.0-pytorch) and compressed versions of them:
forecast one time series, or score a model on GIFT-Eval datasets.

A model name is `<family>_<variant>`. The families are `chronos2`, `timesfm2.5` and `timesfm3`.

| variant | what it is |
|---|---|
| `original` | the model as released (32-bit) |
| `int8` | weights rounded to 8 bits when the model loads |
| `int4` | weights rounded to 4 bits when the model loads |

`chronos2` also has 4-bit GPTQ variants. `python play.py list` shows all models.

Only the weights of the linear layers are rounded. The computation stays in 32-bit, so this
shows the effect of the rounding on accuracy. It does not make the model faster or use less
memory.

The licence of TimesFM 3 allows non-commercial use only. Do not share its weights or a model that
you make from them.

## Start

You need Python 3.10. Each family needs its own environment.

```bash
git clone https://github.com/Shash976/chronos2-playground
cd chronos2-playground
python3.10 -m venv venvs/chronos2
venvs/chronos2/bin/pip install -r requirements.txt
python3.10 -m venv venvs/timesfm2.5
venvs/timesfm2.5/bin/pip install -r requirements-timesfm2.5.txt
python3.10 -m venv venvs/timesfm3
venvs/timesfm3/bin/pip install -r requirements-timesfm3.txt
```

Write the Python of each environment in `models.json`, under `python`. Then run `play.py` with
any of them: it changes to the Python of the model that you give.

```bash
venvs/chronos2/bin/python play.py list
```

A model downloads from Hugging Face the first time you use it (Chronos-2 about 480 MB,
TimesFM 2.5 about 930 MB, TimesFM 3 about 1.3 GB).

One command takes models of one family. To compare families, run `eval` once for each family. All
scores go to the same file.

## Forecast your own series

```bash
python play.py forecast -m chronos2_original chronos2_int8 --csv my.csv --column sales -H 24          # the future
python play.py forecast -m chronos2_original chronos2_int8 --csv my.csv --column sales -H 24 --test   # hold out and score
```

The CSV file needs a header row, with one time step in each row. The results go to
`results/forecast.png` and `results/forecast.csv`.

## Use the GIFT-Eval datasets

Get the data ([Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval)):

```bash
hf download Salesforce/GiftEval --repo-type=dataset --local-dir data
```

To get only some datasets, add for example `--include "m4_weekly/*" "covid_deaths/*"`.

```bash
python play.py info -d ett1/H                                        # series, horizons, windows
python play.py forecast -m chronos2_original chronos2_int4 -d m4_weekly --series 3     # one series
python play.py eval -m chronos2_original chronos2_int8 -d m4_weekly covid_deaths       # whole datasets
python play.py eval -m chronos2_original chronos2_int8 -d ett1/H --term short medium long
python play.py eval -m chronos2_original chronos2_int8 chronos2_int4 -d all                     # 97 configurations, takes hours
```

Scores go to `results/scores.csv`. A run that stops can be started again: it skips the scores
that are already in that file. Use `--redo` to compute them again. MASE and WQL (weighted
quantile loss): lower is better.

The scores of Chronos-2 and its compressed versions on all 97 configurations are in
[`results/gifteval97/`](results/gifteval97/README.md).

## Other datasets

`list`, `info`, `forecast` and `eval` take `--data FOLDER`, for a folder of datasets saved with
Hugging Face `datasets` (columns `item_id`, `start`, `freq`, `target`). Scores then go to
`results/scores_<folder>.csv`.

## Options

- The default is the CPU. Add `--gpu` to use a GPU. If memory runs out, add `--batch 32`.
## Packed 4-bit file

```bash
python pack.py chronos2_gptq chronos2_gptq-packed                        # writes the packed file
python play.py eval -m chronos2_gptq chronos2_gptq-packed -d m4_weekly   # the same scores
```

`chronos2_gptq` is stored as 32-bit numbers that take 4-bit values. `chronos2_gptq-packed` stores the same weights
as 4-bit codes and 32-bit scales, so the file is much smaller. The weights are unpacked to 32-bit
when the model loads, so speed and memory do not change.

## Model and data locations

All locations are in one file, `models.json`. The paths in it are those of the author's
computer. Change them to yours, or leave them: an original model then downloads from Hugging
Face and the datasets are read from `data/`. The `chronos2_gptq` weights are not in this repository.

- `data`: the folder with the GIFT-Eval datasets.
- `python`: the Python of each family.
- `<family>_original`: a local folder with the model, and the Hugging Face name to use without it.
- `<family>_int8`, `<family>_int4`: no files. `round_bits` gives the width.
- Your own 4-bit Chronos-2 weights: add an entry named `chronos2_...` with a `path` to a folder that has a `manifest.json`
  (its `files` entry lists the layer names) and one `<layer>__b4.npy` for each of those layers.
