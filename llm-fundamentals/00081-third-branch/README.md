# F00081 · Which learner should a new branch copy?

**Complete · One order failed · 2026-12-27** · [Plan](../tasks/00068-third-branch.md) · [Gate](../dev/branch_gate.py) · [Training](../dev/third_branch.py) · [Makefile](Makefile)

**The same alarm worked twice. Only one copy took over.** Giving
the last winning learner a twin protected the old stories when that
winner already knew stories. In the reverse order, the new learner
received eight updates out of 512 and the original story learner
lost its old spelling.

[Inspect the first six scores and every update block](/home/user/data/research/llm-fundamentals/exp_00081/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00081/summary.json)

## First decide whether to grow

Resume the [F00064](../00064-local-split/README.md) pairs already trained on
Shakespeare (S) and GPT-4 TinyStories (G), in the two orders SG and
GS. A third set of GPT-3.5 stories either has normal spelling (H in
[F00068](../00068-third-text/README.md)) or has a and e swapped
(X in [F00074](../00074-swapped-vowels/README.md)). Each excerpt
has 128 targets. The old tests are two passages per earlier source.
All scores are bits per character. Lower is better.

[F00080](../00080-pair-alarm/README.md) saw an isolated false alarm
on familiar text. Take the lower of the two mean losses on every
excerpt before either learner updates. Compare its four-excerpt
average with the preceding 128 readings. Require it to exceed their
mean by more than 0.1 and by more than three standard deviations.
Require **four consecutive crossings**. The windows overlap. These
are correlated observations.

Neither order triggered in F00064, the other initialization F00067,
the ordered documents F00072 or the additional 6,144 H excerpts.
In SG there was one isolated crossing in F00064 and one in F00072.
On X the first four crossings were excerpts 3–6 in both orders.
The largest old cost just before the copy was under 0.0004 in both.
The large losses came later.

## Then decide who grows

Copy the winner on excerpt six **after** updating it, with all
optimizer moments and clocks. Split its forecast mass equally. From
then on, all three predict and one learns. Ties favor the copy.
The probability of switching is 1/256 per target, shared between
the alternatives. Forecast weights for the current character can
only depend on earlier observations. Separate tests start uniformly.
No replay, source ID, instruction about spelling or other task cue.

| Order | Excerpts | Live updates | Saved updates | Copy updates | Largest old cost | Gain on X | Online loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | 512 | 501 | 3 | 8 | 0.50387 | 1.37408 | 2.47500 |
| GS | 512 | 2 | 5 | 505 | 0.00400 | 1.41712 | 2.42432 |
| GS | 2,048 | 2 | 5 | 2,041 | 0.00409 | 1.61667 | 2.09813 |
| GS | 6,144 | 2 | 5 | 6,137 | 0.00395 | 1.71065 | 1.95302 |

SG hit the 0.15 stop. GS met the final limits of 0.03 damage and
0.03 gain. Both stayed close to F00074 on the new spelling. At 512
the extra test costs were 0.00064 and 0.00095. Online costs rose
0.00135 and 0.00118 against the two-learner baseline.

Both copied Saved. In SG this was the Shakespeare learner. It won
excerpt six by 0.05379, yet **Live** won the last four on average
by 0.03473. In GS the story learner was Saved, ahead by 0.20790
on the sixth and 0.12327 over four. This suggests using the very
window that prompted the alarm to pick a parent. It is a hypothesis
formed on these examples.

## Cost, verification and scope

The copy takes the bank from 1,124,352 to 1,686,528 parameters.
Forecast calls and resident model and optimizer tensors increase by
50% at the split. Training still updates one learner per excerpt.
No inference timing or peak memory claim.

Run `make test run verify page` from this directory with the five
prior archives. All 21 tests passed. The monitor agreed with a
second implementation using arrays. Pre-copy losses and decisions
matched F00074. Full repeats checked all traces, checkpoints,
optimizer states and scores. The viewer passed 144 block selections.

The alarm was selected after seeing this type of spelling change
and isolated crossings in the development streams. One seed, a
single artificial conflict and at most three learners do not establish
a general mechanism for deciding when to grow or a long-term bound
on memory use.
