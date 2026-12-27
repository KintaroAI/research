# F00040 · Does training beat freezing on fresh passages?

**Complete · 2026-12-27** · [Plan](../tasks/00027-short-returns.md) · [Excerpts](../dev/fresh_excerpts.py) · [Training](../dev/short_returns.py) · [Tests](../dev/test_short_returns.py) · [Makefile](Makefile)

**No.** Allocating each update by prediction error beat allocating it randomly in
both orders. Freezing both models was better still. The winner matched the source
on 98.73% and 99.71% of the updates, so high routing accuracy alone gave a poor
indication of how much the system remembered.

[Inspect each decision](/home/user/data/research/llm-fundamentals/exp_00040/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00040/summary.json)

## Stress test

Use the same starting pairs as [F00039](../00039-slow-return/README.md).
The stored first skill is a saved average, the second lives in the active
network. Each model got its own AdamW clock. The active network kept its state
and 0.001 step size. The stored copy started fresh and warmed up to 0.0001.
Each visit lasted 64 updates, starting with the stored skill. Each update took
one excerpt, 128 new targets. This changed visit length, material and batch size
together. F00039's result alone cannot identify the cause of a difference.

The two models combined probabilities based on previously observed targets,
including earlier bytes within each excerpt. Both models made every prediction
before seeing the target. **Winner** assigned one update at the end of each
excerpt to the model with the higher likelihood. **Random** used a preassigned
independent, balanced tape with the same compute and rates. **Frozen** never
updated either model and still adjusted the prediction mixture. No source ID,
switch signal, history buffer or evaluation examples entered training.

## Score on the stream

S is normalized Shakespeare, G is the GPT-4 portion of TinyStories. Order gives
the first two visits, repeated 16 times. First 8 averages the first eight updates
of each visit. Lower bits per byte are better.

| Order | Rule | S | G | First 8 | Overall |
|---|---|---:|---:|---:|---:|
| SG | Frozen | 2.33411 | 1.59112 | 1.95941 | 1.96262 |
| SG | Random | 2.25124 | 2.11407 | 2.25088 | 2.18266 |
| SG | Winner | 2.15890 | 1.93729 | 2.03331 | 2.04810 |
| GS | Frozen | 2.24600 | 1.64536 | 1.94510 | 1.94568 |
| GS | Random | 2.45419 | 1.72984 | 2.14792 | 2.09202 |
| GS | Winner | 2.31014 | 1.65713 | 1.98009 | 1.98363 |

Winner saved 0.13456 and 0.10838 versus Random, clearing the 0.03 minimum.
It cost 0.08548 and 0.03796 versus Frozen. No arm met the early stop condition.
The saved model received 1,050 and 1,030 of the 2,048 updates under Winner,
compared with exactly 1,024 under Random. There were 26 and 6 source mismatches.
Both orders changed the winning model at 30 of 31 boundaries. Winner also changed
49 and 11 times within visits. The first source-matched update took at most one
extra excerpt in SG and none in GS. A model can already be selected at a boundary
because it won the previous visit's last update on the other source.

## Held-out prediction after 32 visits

Each test starts the mixture at neutral probabilities with learning off.
Old uses the earlier 65,536-target tests. New uses 32,768 additional targets
per source held out from this experiment's online updates.

| Order | Rule | Old S | Old G | New S | New G |
|---|---|---:|---:|---:|---:|
| SG | Frozen | 2.50534 | 1.60366 | 2.43742 | 1.52928 |
| SG | Random | 2.56376 | 2.03360 | 2.51159 | 1.98998 |
| SG | Winner | 2.49717 | 1.96340 | 2.44563 | 1.90332 |
| GS | Frozen | 2.48570 | 1.65704 | 2.39922 | 1.58028 |
| GS | Random | 2.65438 | 1.77362 | 2.62033 | 1.69940 |
| GS | Winner | 2.65858 | 1.69012 | 2.60324 | 1.60455 |

Worst penalties versus Frozen were 0.37403 and 0.20402, well over 0.03.
In both cases the largest loss followed the skill assigned to the live model.
The rate and the inherited optimizer state differ between the two models.
Reduce just the live model's rate next. These are two directions from one
seed on two familiar styles. The larger errors cannot be attributed to only
the 26 or 6 mismatched updates without another control.

## Data and verification

Run `make test run verify page OUT=/tmp/short40` with the F00034 and F00036
archives and the original local corpora. We used the unused training-side suffix
of Shakespeare and stories from rows 5,000–9,999 of data03. The new tests use
a later suffix after a gap and rows 10,000–14,999. The data audit checked exact
digests, unique contiguous 128-byte substrings within each new split and no such
match to any other new split or any of the original six training and test streams.
Shorter phrases may recur. All 21 tests passed. A full rerun compared all model
and optimizer tensors, error traces, branch choices, counts, tests and decisions.
