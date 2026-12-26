# GIFT-Eval scores of Chronos-2 and its compressed versions

These are the scores on all 97 GIFT-Eval configurations. The table gives the average change from
the original model: + is worse. Related datasets count as one group (23 groups).

| model | MASE | WQL | within 1% of the original on both |
|---|---|---|---|
| `chronos2_int8` | +0.02% | +0.15% | 94 of 97 |
| `chronos2_gptq` (4-bit) | +1.09% | +1.69% | 66 of 97 |
| `chronos2_GPTQ-packed-56.edit` (4-bit) | -0.13% | -0.01% | 84 of 97 |

`GPTQ-packed-56.edit` is an edited copy of the packed `gptq` model. Both files are 64 MB; the
original is 478 MB. The largest loss of the edited model is WQL +12.0%, on `bizitobs_service` medium.

## Files

- `chronos2/<variant>.csv`: the scores of one model. For MASE and WQL, lower is better.
- `chronos2/all.csv`: all models together, with the change from the original in percent.

## How the scores were made

- The original, int8 and GPTQ models were scored on a CPU. The edited model was scored with
  `play.py` on an NVIDIA A100 on 2026-12-25.
- On 5 configurations, the original gave the same scores on both (largest difference 0.00002%).
- The edit used no GIFT-Eval data. But one choice in its design was made after the GIFT-Eval scores
  of GPTQ were known (see the report in `wsp/chronos2/opus56edit1224/`).
