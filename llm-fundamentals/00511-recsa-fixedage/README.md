# F511 · A fixed distance of 256 recovered answers but missed retention

**Access passed twice. Retention failed twice.** [Plan](../tasks/00499-recsa-fixedage.md)
· [Checks](../tasks/00499-recsa-fixedage.json) · [Timing rule](../dev/recsa_virtual.py)
· [Runner](../dev/recsa_fixedage.py) · [Tests](../dev/test_recsa_fixedage.py)
· [CPU audit](../dev/audit511.py) · Source `47cb6647` · Tag `exp/00511`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00511/001_fixedage/verified.json)

**At fixed age 256 the reader recovered 39/128 and 153/384
interrupted pairs.** It retained just 38 of the original distance
hint's 70 wins and 145 of 238 on the second panel. Both fell short
of 80%. In the exploratory comparison, age 128 retained 67 of 70
and solved another 23.

## One supplied address, different apparent distances

Freeze Age4 from [F506](../00506-recsa-aging/README.md) and give
the reader the correct aligned group of eight IDs as in
[F510](../00510-recsa-reopen/README.md). At question q, start the
eight rotary positions at q minus the listed age. Keep source order
and the cue's offset. Age 256 places the cue 249–256 IDs before q.
TrueNear uses the exact original distance, which depended on knowing
the interruption length. The virtual keys can occupy the same slots
as local items. Values and prior weights stay fixed. The displaced
group 64 IDs away gets the same slots. No weights are trained.

| Stories | Placement | Paired wins | Same wins as TrueNear | First / edits | Peak cue weight | Net over TrueNear |
|---|---|---:|---:|---:|---:|---:|
| 128 | Ordinary Age4 | 0 | 0 | 18/256 | — | −70 |
| 128 | TrueNear | 70 | 70 | 79/256 | 11.87% | 0 |
| 128 | **256** | 39 | 38 | 45/256 | 6.40% | −31 [−41, −21] |
| 128 | 128 | 90 | 67 | 101/256 | 15.89% | +20 [11, 29] |
| 128 | 512 | 5 | 5 | 18/256 | 0.72% | −65 [−76, −54] |
| 128 | 1,024 | 0 | 0 | 18/256 | 0.11% | −70 [−81, −59] |
| 384 | Ordinary Age4 | 0 | 0 | 38/768 | — | −238 |
| 384 | TrueNear | 238 | 238 | 228/768 | 12.49% | 0 |
| 384 | **256** | 153 | 145 | 134/768 | 6.36% | −85 [−103, −67] |

Each pair requires strict preference between two names under both
edits. First counts full-vocabulary choices on individual prompts.
Peak averages the maximum single-head weight on the cue over layers
and heads for each edit. The displaced controls solved zero pairs
at every age. At 256 they had 18 and 38 correct first choices,
respectively. True256 gained 39 [29, 50] and 153 [134, 172] pairs
over both these controls and ordinary Age4. Intervals are paired
95% bootstrap estimates, resampling stories 5,000 times with
seed 5111. Age 512 missed the ten-win floor despite a positive
interval over the displaced control, +5 [1, 10].

## Scope and verification

The 128 original stories used [F431](../00431-recsa-distance/README.md)
breaks. The second panel used [F494](../00494-recsa-delegate/README.md)'s
other 384 story indices with the full 15,360-ID interruptions stored
in [F452](../00452-recsa-unseen/README.md). The two panels have
different insertion rules. Both are open and previously studied.
The 384-story TrueNear control solved 238 before admission, above
the required 120. Only age 256 was tested on that panel here.
[F514](../00514-recsa-confirmage/README.md) checks the exploratory
age 128. These results still assume knowledge of the useful
eight-token group and the time to retrieve it.

Use the [Makefile](Makefile) with GPU 0, F146 cache and listed
archives. Run `make test preflight` in a fresh output directory,
inspect and admit, then `make run verify`. Setup verified source
assignments, leading spaces, temporal bounds, literal phases,
suffix isolation and exact reference forecasts. Fresh-process
replay matched all saved outputs, including attention. Independent
CPU checks and both development suites passed.
