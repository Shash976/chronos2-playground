# Scripts of the 56.edit experiment

`GPTQ-packed-56.edit` was made on 2026-12-24 from `gptq-packed`. The report is `../report.html`.

## Rebuilt recipe (this folder)

The final recipe only, tidied, with settings fixed to the values that were used. Work files go to
`$WSP_WORK` (default `../work`, about 450 MB). Use the Python named in `models.json`. Editing needs a
GPU with 4 GB of memory and nothing else running on it. Only the `unused` datasets are read.

```bash
for s in 1 2 3 4; do python 1_data.py train $s 500; done       # editing windows
for w in val seen new grp; do python 1_data.py $w; done        # tuning and test windows
python 1_data.py targets train_1 train_2 train_3 train_4 val seen new grp    # the original's forecasts
python 2_statistics.py plain; python 2_statistics.py forecast
python 3_codes.py                      # step 1
python 4_scales.py                     # step 2, about 20 minutes
python 5_build.py OUT.safetensors      # packed copy; refuses to overwrite a file
python 6_controls.py; python 7_weights.py; python 8_report.py   # ../numbers, then ../report.html
```

Checked on 2026-12-25 with 24 editing batches and 20 scale updates: every step runs and `5_build.py` writes
a valid file. The full recipe has not been rerun. `6_controls.py` reproduces the reported held-out numbers.

## Exact originals (`as_run/`)

Recovered from the session log, each as it last ran. They point to a temporary folder that no longer
exists, and to the weight folders as they were before the reorganization, so they are a record rather
than something to run.

| step | scripts |
|---|---|
| first look at the codes and scales | `grid.py` `more.py` `infer.py` `a.py` `b.py` |
| comparison with the original | `arch.py` `cmp.py` `exact.py` `zero.py` |
| reading your GIFT-Eval results | `g97.py` `why.py` |
| check of the packed file; rewritten neurons | `pk.py` `run.py` |
| shared code, data, baselines, speed test | `lib.py` `data.py` `base.py` `ref.py` `prof.py` |
| step 1, first version (equal weighting) | `hess.py` `cd.py` `chk.py` |
| step 1, final version (forecast weighting) | `hess2.py` `cd2.py` `val.py` |
| step 2, trials and final run | `kd.py` |
| packing, held-out tests, what changed | `build.py` `groups.py` `final.py` `what.py` `sum.py` |

Settings of the final run: `cd2.py .02 0.5 cd2_0.5.pt`, then
`kd.py --init cd2_0.5.pt --steps 2000 --every 400 --lv 0 --ls 4e-4 --b1 .95 --out kd2.pt`.
`lib.py`, `hess.py` and `kd.py` were changed during the session; these are the last versions. The first
trials of `kd.py` let a code start 0.49 of a level away from its value; later ones used 0.3 to 0.4 (`--margin`).
