# F473 · Sampling ran 4.68 times as fast at 262,144 positions once prepared

**Both sweeps passed.** [Plan](../tasks/00461-recsa-sampled.md) ·
[Checks](../tasks/00461-recsa-sampled.json) ·
[Sampler](../dev/recsa_rolltime.py) · [Runner](../dev/recsa_sampled.py) ·
[Tests](../dev/test_recsa_sampled.py) · [Audit](../dev/audit473.py) ·
Source `6a756c18` · `exp/00473` ·
[Scores](/home/user/data/research/llm-fundamentals/exp_00473/001_sampled/verified.json)

**At a quarter million positions, each sampled subword took
.372 milliseconds on the tree and 1.742 on Dense.** The advantage
exceeded 10% from 16,384 on both sweeps. First use could reverse
the result. At 262K the first tree preparation and generation
took 27.57 seconds versus 5.04 for Dense. The second took .85
versus 5.03. This is a machine and implementation comparison.
[F431](../00431-recsa-distance/README.md) shows how the fast reader
can still lose a distant clue.

## Feed back the actual samples

[F458](../00458-recsa-latency/README.md) advanced 64 known IDs.
Here both readers consume one real ID after prefill, project
to the full 10,000-word vocabulary, sample at temperature .85
and feed back each sample. Each trajectory gets 256 steps ending
at the given capacity. Tree builds a parent after every eight
completed children, including recursive carries. It uses three or
four reusable CUDA graphs, replayed one step at a time. Dense has
four graphs specialized to known positions, one dispatch per
64 steps. Inputs and outputs stay on the GPU. Each pair starts
from the same prompt and shared random draws. The models have
different weights and generate their own histories.

| Capacity | Dense µs per step | Tree µs per step | Speed ratio | Dense / Tree KV MiB |
|---:|---:|---:|---:|---:|
| 1,024 | 325.9 / 327.5 | 318.7 / 318.8 | 1.02 / 1.03 | 4 / 4.56 |
| 4,096 | 342.1 / 344.3 | 320.4 / 321.2 | 1.07 / 1.07 | 16 / 18.25 |
| 16,384 | 437.8 / 439.3 | 337.5 / 339.9 | 1.30 / 1.29 | 64 / 73.13 |
| 65,536 | 722.8 / 725.1 | 362.4 / 363.7 | 1.99 / 1.99 | 256 / 292.56 |
| 131,072 | 1043.6 / 1051.6 | 362.3 / 365.9 | 2.88 / 2.87 | 512 / 585.13 |
| 262,144 | 1741.7 / 1743.0 | 372.0 / 372.2 | 4.68 / 4.68 | 1024 / 1170.25 |

Medians of eight paired trials after two warmups, ascending
and descending sweeps. Synchronized wall time on an RTX 3090.
Even the largest single difference between event and wall time
was under .17 microseconds per step. Compact keys use BF16.
The rolling tree alone also ran **2,048** steps ending at
262,144 with five graphs, at 362.9 and 361.4 microseconds.
There is no matched Dense measurement for that horizon.

## The first request

Seconds for the full procedure including noise generation,
allocation, prompt processing, preparing the graphs including
warm steps and the first 256 samples. Exclude loading models and
validation. The script constructs new graph objects each time.

| Capacity | Dense, first / second | Tree, first / second |
|---:|---:|---:|
| 1,024 | 2.459 / 2.107 | .792 / .267 |
| 4,096 | 2.065 / 2.118 | .300 / .268 |
| 16,384 | 2.098 / 2.199 | .344 / .319 |
| 65,536 | 2.396 / 2.471 | .474 / .436 |
| 131,072 | 2.998 / 3.005 | 52.355 / .588 |
| 262,144 | 5.036 / 5.025 | 27.574 / .847 |

At 131K the first tree prompt and graph preparation took
26.42 and 25.77 seconds, falling to .253 and .159 seconds on
the second sweep. Graph capture alone accounted for only .054
seconds of the first preparation. This is consistent with
first-use compilation. We did not isolate compiler time or
flush the compiler cache. Dense captures are expensive in this
implementation too. The shared 256-step draw array adds
10,240,000 bytes, and 2,048 draws use 81,920,000. Neither the
draws nor graph storage are included in the KV column.

## Verification

Use [Makefile](Makefile) with a fresh OUT, F146 CACHE, the
recorded checkpoints and GPU 0 isolated. Run `make test preflight`,
inspect setup and admit, then `make run verify`. The tree must
reproduce [F468](../00468-recsa-rolling/README.md) on every
overlap. Both paths check all sampled IDs and cache fingerprints
against eager execution, change the first draw, overwrite unused
tails and regenerate. The two sweeps used the same prompts and
draws. Verify in a fresh process and independently recount raw
timings, schedules, samples, memory and decisions on CPU.

Fresh replay reproduced every trajectory and cache digest. The
independent timing audit and both development suites passed.
