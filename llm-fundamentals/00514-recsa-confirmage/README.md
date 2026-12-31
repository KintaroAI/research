# F514 · Age 128 recovered 297 of 384 interrupted pairs

**Confirmation passed.** [Plan](../tasks/00502-recsa-confirmage.md)
· [Checks](../tasks/00502-recsa-confirmage.json) · [Runner](../dev/recsa_confirmage.py)
· [Timing rule](../dev/recsa_virtual.py) · [Tests](../dev/test_recsa_confirmage.py)
· [Audit](../dev/audit514.py) · Source `d07d54dc` · Tag `exp/00514`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00514/001_confirmage/verified.json)

**Given the address, the frozen reader solved 297 of 384 interrupted
name pairs when the eight retrieved keys appeared 128 positions
before the question.** It retained 231 of 238 wins from restoring the
original story timing and all 153 wins at age 256. It also solved
120 pairs when both edits had to win over the entire vocabulary.

## What was confirmed

[F511](../00511-recsa-fixedage/README.md) selected 128 from four
fixed ages on the first 128 stories. Only age 256 was tested then
on the other 384. Here we tested 128 on those other stories,
using the same two name edits, 15,360-ID breaks and
[F506](../00506-recsa-aging/README.md) Age4 weights. This was a
prospective test of one additional age on previously used open data.

At question q, show the aligned eight-token group containing the
edited cue to all heads and layers. Replace the one mean over 512
positions with these eight individual keys and values. They keep
the same combined prior mass of eight. Advance just the rotary key
positions to q−128 through q−121. The edited cue can occur anywhere
inside those eight slots. Keep the original local keys, so these
virtual positions can coincide with real items. Wrong128 takes the
eight 64 positions away by flipping bit six of their start, using
the same slots. TrueNear uses the correct group with the original
pre-interruption distance, which requires knowing the break length.

| Read | Pairs /384 | Same TrueNear wins | First /768 | Both first /384 | Peak weight |
|---|---:|---:|---:|---:|---:|
| Ordinary Age4 | 0 | 0 | 38 | 0 | — |
| Wrong128 | 0 | 0 | 41 | 0 | 0.60% |
| True256 | 153 | 145 | 134 | 40 | 6.36% |
| TrueNear | 238 | 238 | 228 | 79 | 12.49% |
| **True128** | **297** | **231** | **322** | **120** | **16.74%** |

A pair requires favoring the matching name over its alternative
under both edits. First counts individual top choices from all
10,000 text IDs. Peak averages the strongest single head's weight
over layers and heads at the cue offset for each input.

True128 gained 297 [281, 313] pairs over both ordinary Age4 and
Wrong128, 144 [125, 162] over True256 and 59 [44, 75] over
TrueNear. These are paired 95% bootstrap intervals across 384
stories, 5,000 draws with seed 5141. Seven TrueNear wins were
lost and 66 gained. An exploratory spelling check found 201/257
wins when the cue and answer used the same token ID and 96/127
when one occurrence included a leading space.

## Limits and verification

The reader received the **correct address and the question time**.
The result establishes that a constant virtual distance can work
on these interruptions. It cannot show that the reader can locate
that earlier group, choose when to retrieve, or safely accept bad
addresses in ordinary text. The natural story order was broken
artificially. The direction of the effect could differ on other
models or tasks.

Run the [Makefile](Makefile) with GPU 0, F146 cache, listed archives
and a fresh output directory. Use `make test preflight` then inspect
and admit before `make run verify`. All assignments matched the
[F452](../00452-recsa-unseen/README.md) and [F494](../00494-recsa-delegate/README.md)
stories. The intact spelling, literal rotations, prior, future edits
and exact TrueNear and True256 reference forecasts passed setup.
A fresh process reproduced all outputs and an independent CPU
recount verified placements, scores, attention and decisions.
Both development suites passed.
