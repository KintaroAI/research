# F00124 · How much of a writing specialist must be private?

**Complete · 28 December 2026** · Source `exp/00124` (`78549303`) · [Plan](../tasks/00112-private-style.md) · [Training](../dev/private_style.py) · [Reproduce](Makefile)

**All seven restricted pairs retained what they learned.
None matched two full learners in both orders.** The closest
trained only the feedforward layers. It passed in SG.
In GS the gap on live Shakespeare was 0.0370 bits per
character, 0.0070 beyond the 0.03 limit. Its final
Shakespeare gap was only 0.0280. These branches struggled
most with acquisition.

[Compare the groups and their costs](/home/user/data/research/llm-fundamentals/exp_00124/001_private/comparison.html) · [All measurements](/home/user/data/research/llm-fundamentals/exp_00124/001_private/summary.json)

## Hold the allocation fixed

Give each candidate [F122](../00122-natural-practice/README.md)
Winner's exact assignment after each forecast. Use both
orders of past exposure, Shakespeare first (SG) or GPT stories
first (GS), one seed 2701. Only private parameters get inherited
moments and updates. The two paths share one frozen copy of
everything else. Keep the 0.0001 rate, one 128-target update
per passage and equal starting shares over the 96 scored
characters, adjusted after each observation. Interleave
2,048 fresh Shakespeare passages and 6,144 stories, then
train on 4,096 stories. No replay or source labels. Score
506 open passages per source without updating. The closed
exam stayed sealed.

These are offline allocations. They require the earlier
full experiment. An independent pair may choose differently.

## Identical allocations, different speed

Lower scores are better. Final S is held Shakespeare after
return. Worst is the largest excess in bits per character
over Full on either held style after mixing or return, or
on any of the four live comparisons. The limit is 0.03.

| Private group | Added weights | SG final S | GS final S | SG worst | GS worst |
|---|---:|---:|---:|---:|---:|
| Single | 0 | 2.94032 | 2.96962 | — | — |
| Vectors | 3,072 | 2.77697 | 2.85730 | 0.34815 | 0.41589 |
| Interface | 49,408 | 2.79704 | 2.83724 | 0.37535 | 0.40111 |
| Middle | 117,248 | 2.59586 | 2.64790 | 0.16471 | 0.19565 |
| Attention | 196,608 | 2.60182 | 2.64911 | 0.15797 | 0.19642 |
| First | 197,760 | 2.50631 | 2.53994 | 0.08165 | 0.11168 |
| Last | 197,760 | 2.66964 | 2.71716 | 0.22602 | 0.26447 |
| Feedforward | 314,624 | 2.45790 | 2.48065 | 0.02637 | 0.03700 |
| Full | 562,176 | 2.44385 | 2.45269 | 0 | 0 |

First beat Last at equal size. The smaller Middle also beat
Last in both orders. Every restricted pair passed the gain,
retention and story stability tests. The largest rise in
Shakespeare loss during return was 0.00135 versus Single's
0.27610 and 0.29917. Vectors missed the final story margin
against Single in SG. Every other failure was against Full.

On the first 256 Shakespeare passages Feedforward cost 2.9009
and 2.9869 versus Full's 2.8563 and 2.9361. On the last 256
those costs were 2.4644 and 2.4904 versus 2.4497 and 2.4685.
Feedforward's final story losses were 1.65110 and 1.61281,
against Full's 1.64707 and 1.61817. Feedforward preferred
a different update on 48 and 42 of the 12,288 passages.
Let it make those decisions next. Compare adding a small
group to it with allocating a similar budget to two blocks.

## Costs and checks

Feedforward used 876,800 distinct inference weights against
1,124,352 for Full, 22.0% fewer. Weights and moments took
8,541,184 against 13,492,224 bytes. Both predicted 3,145,728
targets, twice Single's cost. This excludes transient tensors,
offline tests and the earlier run to choose the assignments.
Original CPU training loops including checkpoints took 276–323
seconds per job, 316–318 for Feedforward under concurrent
load. This was no controlled speed comparison. A different
rate or initialization could change the ranking.

Use `make run page verify OUT=/tmp/private-a` from this
directory with the F122 archive. Repeat with another fresh
output and compare via
`make compare OUT=/tmp/private-a REPEAT=/tmp/private-b`.
All 22 tests passed before and after. Both sets of 14 runs
matched on every saved prediction, assignment, logical state,
score and viewer. The [independent verifier](../dev/verify_private_style.py)
checked shared storage, clocks, moments, frozen values,
assignments and double precision samples. Offline Chromium
checked 90 checkpoint views at each of six widths.

[Run log](/home/user/data/research/llm-fundamentals/exp_00124/run.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00124/source.sha256) · [184 result hashes](/home/user/data/research/llm-fundamentals/exp_00124/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00124/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00124/compare.log)
