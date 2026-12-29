# F192 · How small can the stored message be?

**Passed · 29 December 2026** · [Plan](../tasks/00180-latent-bits.md) · [Results](/home/user/data/research/llm-fundamentals/exp_00192/001_bits/verified.json) · [Hypothesis](../../LEARNED_SUMMARIES.md)

**Four bits per coordinate was the smallest tested format that passed
both readers.** Each 128-byte message replaces 8,192 bytes of full
precision contextual states. It is still 16× the raw eight text
bytes. The two shared tables add 2,048 bytes for integer formats.
For 16,384 records, four-bit storage totals 2,099,200 bytes including
the tables. This excludes model weights and any retrieval index.

## Paired results

Use precisely the open groups from [F191](../00191-latent-recipient/README.md).
Percent of bytes / exact groups. State error divides squared error
over all 16,384 groups by that of the constant training mean. This
sample differs from [F190](../00190-latent-message/README.md).

| Format | Bytes | 14,205 seen | 2,179 unseen | All | State error % | Passed |
|---|---:|---:|---:|---:|---:|---|
| FP32 | 1024 | 99.70 / 97.82 | 98.51 / 89.86 | 99.55 / 96.76 | 4.032 | yes |
| FP16 | 512 | 99.71 / 97.82 | 98.51 / 89.86 | 99.55 / 96.77 | 4.032 | yes |
| 8 bits | 256 | 99.70 / 97.75 | 98.49 / 89.77 | 99.54 / 96.69 | 4.039 | yes |
| 4 bits | 128 | 99.52 / 96.53 | 98.02 / 86.51 | 99.32 / 95.20 | 4.860 | yes |
| 2 bits | 64 | 92.33 / 54.57 | 89.78 / 42.22 | 91.99 / 52.92 | 14.657 | no |
| 1 bit | 32 | 57.91 / 1.46 | 55.77 / 0.83 | 57.62 / 1.37 | 52.248 | no |

Four bits lost 73 whole unseen groups relative to FP32. Reassigning
messages left zero exact hits at every precision. Even when 89.78%
of unseen bytes survived at two bits, 1,259 groups had an error.
The gates allowed 2 and 5 points of loss on unseen bytes and
groups and a 25% relative increase in pooled state error. Four
bits added 20.5% state error. One start, fixed mid-rise quantizers
and one calibration row. Three-bit coding and training a codec to
accept quantization remain open. This measures stored states.
Changing precision saves no computation in the FP32 readers.

## Reproduction

[Driver](../dev/latent_bits.py) · [Tests](../dev/test_latent_bits.py) · [Makefile](Makefile).
Code `5c5e1001`. Run `make test preflight`, review admission, then
`make run verify` on the 4090 with the F146 cache and F157, F190
and F191 archives. All models remained frozen. Use little-endian
float formats or pack the first coordinate into the low bits. The
first row of training supplied per-coordinate statistics. Files
named by bit width hold the actual payloads. No side channel per group.

Three tests, the topic suite, an independent unpacker and checks
of the FP32 predictions, perturbations and isolation passed. An
initial NumPy decision flag failed JSON serialization. After a scalar
conversion we repeated admission and scoring. All payloads, hashes,
predictions and losses verified after reload. A separate tally
recovered the same scores. No closed exam.
