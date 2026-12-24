# Chronos-2 playground

Run [Chronos-2](https://huggingface.co/amazon/chronos-2) and compressed versions of it: forecast
one time series, or score the model on GIFT-Eval datasets.

| model | what it is |
|---|---|
| `original` | Chronos-2 as released (32-bit) |
| `int8` | weights rounded to 8 bits when the model loads |
| `int4` | weights rounded to 4 bits when the model loads |

Only the weights of the linear layers are rounded. The computation stays in 32-bit, so this
shows the effect of the rounding on accuracy. It does not make the model faster or use less
memory.

## Start

You need Python 3.10.

```bash
git clone https://github.com/Shash976/chronos2-playground
cd chronos2-playground
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python play.py list
```

The model downloads from Hugging Face the first time you use it (about 480 MB).

## Forecast your own series

```bash
python play.py forecast -m original int8 --csv my.csv --column sales -H 24          # the future
python play.py forecast -m original int8 --csv my.csv --column sales -H 24 --test   # hold out and score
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
python play.py forecast -m original int4 -d m4_weekly --series 3     # one series
python play.py eval -m original int8 -d m4_weekly covid_deaths       # whole datasets
python play.py eval -m original int8 -d ett1/H --term short medium long
python play.py eval -m original int8 int4 -d all                     # 97 configurations, takes hours
```

Scores go to `results/scores.csv`. A run that stops can be started again: it skips the scores
that are already in that file. Use `--redo` to compute them again. MASE and WQL (weighted
quantile loss): lower is better.

## Other datasets

`list`, `info`, `forecast` and `eval` take `--data FOLDER`, for a folder of datasets saved with
Hugging Face `datasets` (columns `item_id`, `start`, `freq`, `target`). Scores then go to
`results/scores_<folder>.csv`.

## Options

- The default is the CPU. Add `--gpu` to use a GPU. If memory runs out, add `--batch 32`.
## Packed 4-bit file

```bash
python pack.py gptq gptq-packed                        # writes the packed file
python play.py eval -m gptq gptq-packed -d m4_weekly   # the same scores
```

`gptq` is stored as 32-bit numbers that take 4-bit values. `gptq-packed` stores the same weights
as 4-bit codes and 32-bit scales, so the file is much smaller. The weights are unpacked to 32-bit
when the model loads, so speed and memory do not change.

## Model and data locations

All locations are in one file, `models.json`. The paths in it are those of the author's
computer. Change them to yours, or leave them: the original model then downloads from Hugging
Face and the datasets are read from `data/`. The `gptq` weights are not in this repository.

- `data`: the folder with the GIFT-Eval datasets.
- `original`: a local folder with Chronos-2, and the Hugging Face name to use without it.
- `int8`, `int4`: no files. `round_bits` gives the width.
- Your own 4-bit weights: add an entry with a `path` to a folder that has a `manifest.json`
  (its `files` entry lists the layer names) and one `<layer>__b4.npy` for each of those layers.
