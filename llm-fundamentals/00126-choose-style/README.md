# F00126 · Can a smaller branch choose its own practice?

**Complete · 28 December 2026** · Source `exp/00126` (`ed70a950`) · [Plan](../tasks/00114-choose-style.md) · [Training](../dev/choose_style.py) · [Reproduce](Makefile)

**Three of six smaller pairs passed in both prior orders.**
The smallest passing pair kept the feedforward layers,
positions, tied character embedding and final normalization
private. It used **17.6% fewer inference weights and 29.4%
less storage for weights and moments** than two whole
Transformers. Both still predict every character.

[Inspect the shared and private layers](/home/user/data/research/llm-fundamentals/exp_00126/001_choose/comparison.html) · [All scores and counts](/home/user/data/research/llm-fundamentals/exp_00126/001_choose/summary.json)

## Let each pair decide

Repeat [F124](../00124-private-style/README.md) with the
update assigned to the better of each pair's own two
forecasts. Use all 128 targets, ties to the first copy.
Start each scored 96-character suffix with equal shares
and adjust them after observing each character. Keep the
shared layers frozen in one allocation. Inherit separate
moments, clip at 1 and use AdamW at effective 0.0001.

Both copies start identical. Use both [F122](../00122-natural-practice/README.md)
histories, prior Shakespeare first (SG) or GPT stories first
(GS), seed 2701. Train on 2,048 Shakespeare passages interleaved
with 6,144 stories, followed by 4,096 stories. Use 506 unseen
passages per style for the open tests. No labels, previous
assignments, test feedback, replay or closed exam.

## How close were these pairs to Full?

Worst is the largest excess in bits per character on either
held style after mixing or return, either live source, the
combined mix or the return. Lower is better. The limit is
0.03. Final S is held Shakespeare after the return.

| Private group | Private weights per copy | SG worst | GS worst | SG final S | GS final S |
|---|---:|---:|---:|---:|---:|
| Single | — | — | — | 2.94032 | 2.96962 |
| Feedforward | 314,624 | 0.02813 | 0.03962 | 2.45833 | 2.48118 |
| Two | 315,008 | 0.02197 | 0.03627 | 2.45621 | 2.47541 |
| Norms | 316,416 | 0.02162 | 0.03332 | 2.45622 | 2.47925 |
| **Interface** | **364,032** | **0.02317** | **0.02900** | **2.45229** | **2.47427** |
| Early | 380,160 | 0.01024 | 0.02993 | 2.44603 | 2.46349 |
| Late | 380,160 | 0.01882 | 0.02689 | 2.45726 | 2.47957 |
| Full | 562,176 | 0 | 0 | 2.44385 | 2.45269 |

Two uses the first two blocks. Norms adds all one-dimensional
parameters to Feedforward. Early and Late add attention in the
first or last block to Feedforward. Late had the smallest worst
gap and Early came within 0.00007 of failing. All six cleared
the gain, retention, story stability and Single criteria.
The only failures were on live Shakespeare in GS. Feedforward
alone missed by more with its own decisions than with F124's
fixed ones, 0.00962 versus 0.00700.

Interface cost 2.91076 and 2.97972 on the first 256
Shakespeare passages against Full's 2.85628 and 2.93607.
On the last 256 the costs were 2.45914 and 2.48397 versus
2.44967 and 2.46849. Interface lost 0.00039 and 0.00144
on Shakespeare through return and ended at 1.64284 and
1.61127 on stories. Single finished at 1.63672 and 1.60732
on stories and lost 0.27610 and 0.29917 on Shakespeare.

## Why 12,195 disagreements still worked

In SG, the first copy took 2,046 Shakespeare passages here
while Full gave the same number to the second. Of 12,288
updates, 12,195 went to different copy indices. Exchanging
the names leaves just 93 differing decisions. In GS the first
copy took 2,045 Shakespeare passages and only 63 decisions
differed from Full without renaming. The second copy received
4,085 and 4,082 updates on returning stories.

Interface stored 926,208 distinct weights and 9,529,344
bytes including Adam moments against Full's 1,124,352 and
13,492,224 bytes. Late used 942,336 and 9,851,904 bytes.
This excludes gradients, activations and transient allocations.
Each pair predicted 3,145,728 live targets versus Single's
1,572,864. The original training loops including tests took
286–317 seconds per job under concurrent CPU load.

These comparisons reuse one schedule and two histories of
one seed. We offered the split at the start and searched
six variants after F124. The margin is narrow. Test Interface
and Late with automatically timed backup promotion and a
moving shared model before assuming the savings combine.

## Verification

With F122 available run `make run page verify OUT=/tmp/choose-a`
in this folder. Repeat to a new location and use
`make compare OUT=/tmp/choose-a REPEAT=/tmp/choose-b`.
Both sets of 12 trajectories reproduced all arrays, logical
states, scores and HTML. Twenty tests passed before and after.
[Independent verification](../dev/verify_choose_style.py)
covered storage aliases, inherited moments and steps, first
writes, assignments, double precision samples and scores.
Chromium checked 80 views offline at each of six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00126/source.sha256) · [158 results](/home/user/data/research/llm-fundamentals/exp_00126/results.sha256) · [Audit](/home/user/data/research/llm-fundamentals/exp_00126/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00126/compare.log)
