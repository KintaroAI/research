# F00131 · Does repeated surprise protect the new skill?

**Complete · 28 December 2026** · Source `exp/00131` (`7daea0a1`) · [Plan](../tasks/00119-twice.md) · [Training](../dev/twice_learn.py) · [Reproduce](Makefile)

**A backup just four updates old became the Shakespeare
specialist.** On both gradual changes, Twice promoted it at
passage 32 of the mix. Through 4,124 further stories Shakespeare
loss changed by −0.00003 and +0.00072 bits per character.
The rolling average missed both changes and lost 0.39839
and 0.40029. The cost of keeping both skills was about 0.012
extra bits per character on the final story tests against
learning alone, plus a second forecast after promotion.

[Inspect the triggers, updates and losses](/home/user/data/research/llm-fundamentals/exp_00131/001_twice/comparison.html) · [All measurements](/home/user/data/research/llm-fundamentals/exp_00131/001_twice/summary.json)

## Use the timing rule during learning

[F130](../00130-rare-passages/README.md) selected a rule on
already measured losses. Keep two histories, one of mean
loss on targets 1–32 and one on targets 33–128. Call a passage
difficult if both losses exceed their respective preceding
256-passage means by more than three sample standard deviations.
After two such observations in a span of 128, promote the
latest 64-passage backup. Keep its weights, moments and clock.
This decision first affects the next prediction.

Both copies now forecast. Start with equal shares on the
96-target suffix and reweight after each observed character.
The copy with lower loss over the complete 128 targets earns
the one AdamW update at rate 0.0001, ties to the moving copy.
No labels, onset times, replay, test feedback or closed exam.

Use F130's two prior orders SG and GS on Early, Late, Fresh
and Gradual, seed 2701. That tests learning on the data used
to select the detector. Separately check the **new** Twice
outcomes for [F128](../00128-first-shakespeare/README.md)'s
two story-only starts on Fresh. Even these starts share the
same shuffled text. All ten runs contain 16,384 passages,
including a mix of 2,048 Shakespeare passages and 6,144
stories. Score the 506 open probes of each style six times.

## Who took the new work?

Delay counts from mixture start. Age counts updates since
the promoted snapshot. S and Return count updates given to
that copy on Shakespeare and returning stories respectively.
First and Last are live losses on 256 Shakespeare passages
each. Switches count changes in the update recipient.

| Start | Mix | Delay | Age | S | Return | Switches | First | Last |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SG | Early | 19 | 39 | 2 | 4,131 | 3,097 | 2.8733 | 2.4439 |
| SG | Late | 19 | 7 | 6 | 4,100 | 3,099 | 2.8772 | 2.4443 |
| SG | Fresh | 15 | 51 | 2 | 4,117 | 3,169 | 2.8282 | 2.4685 |
| SG | Gradual | 32 | 4 | 2,037 | 9 | 3,832 | 2.9626 | 2.4692 |
| GS | Early | 19 | 39 | 1 | 4,132 | 3,113 | 2.9281 | 2.4630 |
| GS | Late | 19 | 7 | 0 | 4,101 | 3,111 | 2.9201 | 2.4632 |
| GS | Fresh | 5 | 41 | 2,041 | 6 | 3,184 | 2.8960 | 2.4812 |
| GS | Gradual | 32 | 4 | 2,022 | 11 | 3,874 | 3.0494 | 2.4818 |
| 2702 | Fresh | 5 | 41 | 2,033 | 8 | 3,152 | 2.8648 | 2.5497 |
| 2703 | Fresh | 18 | 54 | 6 | 4,116 | 3,123 | 2.8460 | 2.5359 |

The last two starts saw only stories in earlier training.
The backup took **2,033** Shakespeare updates in one and
**six** in the other. On Gradual it took 2,037 and 2,022.
It also won 1,215 and 1,238 ordinary stories during the mix.
Specialization became much stronger by the return.

## What the pair kept

Change measures the increase in Shakespeare loss from mix
end to final test. The last two columns are final scores for
Twice. All scores in bits per character. Lower is better.

| Start | Mix | Twice change | Single change | Permanent change | Final Shakespeare | Final stories |
|---|---|---:|---:|---:|---:|---:|
| SG | Early | +0.00004 | +0.29018 | +0.00048 | 2.43887 | 1.62991 |
| SG | Late | -0.00017 | +0.28581 | +0.00040 | 2.43937 | 1.63320 |
| SG | Fresh | -0.00022 | +0.32038 | -0.00015 | 2.43788 | 1.62893 |
| SG | Gradual | -0.00003 | +0.39839 | -0.00025 | 2.43659 | 1.63238 |
| GS | Early | +0.00136 | +0.30383 | +0.00427 | 2.44693 | 1.60007 |
| GS | Late | +0.00101 | +0.30825 | +0.00467 | 2.44697 | 1.60659 |
| GS | Fresh | -0.00030 | +0.32504 | +0.00143 | 2.44957 | 1.60231 |
| GS | Gradual | +0.00072 | +0.40029 | +0.00331 | 2.45084 | 1.60591 |
| 2702 | Fresh | +0.00217 | +0.31448 | +0.00573 | 2.52090 | 1.66935 |
| 2703 | Fresh | -0.00280 | +0.31505 | +0.00571 | 2.50092 | 1.64615 |

All ten passed every individual [0.03 comparison](../dev/twice_score.py)
against Single and Permanent, including both live components,
the entire mix and return. They also met the comparison to
Rolling wherever it had passed. The eight distinct matched
story controls raised no alarm. Early and Late share Plain.
The six old abrupt cases, two gradual cases and two new starts
are three separate checks with overlapping inputs.

Every learner took 16,384 updates. With a full backup Twice
kept 13,492,224 bytes of weights and optimizer moments, like
Permanent. It saved 12.42–12.52% of Permanent's 4,194,304
live target forecasts. The split remained for the rest of
each run. There was no test of when to relinquish it.

**The largest uncertainty is the spacing of rare events.**
In this gradual order the first two Shakespeare passages
arrived at 22 and 32. Both were difficult. A different order
could separate them or put two hard ordinary passages together.
Test the same procedure without retuning across new ordinary
texts and schedules.

## Reproduce

[Plan](../tasks/00119-twice.md) `7603be17` preceded
training. With the F123, F125, F127, F128 and F130 archives
run `make run page verify OUT=/tmp/twice-a`. Repeat with
the independently reproduced inputs, then
`make compare OUT=/tmp/twice-a REPEAT=/tmp/twice-b`.
Gradual uses the same six checkpoint times as Fresh, so its
state records use Fresh for the schedule key.

The [independent audit](../dev/verify_twice.py)
[checked triggers, controls, assignments, moments, samples and scores](/home/user/data/research/llm-fundamentals/exp_00131/full.log).
All ten trajectories [reproduced](/home/user/data/research/llm-fundamentals/exp_00131/compare.log).
[16 tests](/home/user/data/research/llm-fundamentals/exp_00131/tests-after.log)
passed before and after. [Offline checks](/home/user/data/research/llm-fundamentals/exp_00131/browser.log)
covered 240 checkpoint views and 5,120 windows at each
of six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00131/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00131/results.sha256)
