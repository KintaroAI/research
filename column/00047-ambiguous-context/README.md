# c/00047 · Can preceding context resolve two valid readings?

**Complete · 2026-12-27** · Source `c/00047` (`521e97e4`) · [Plan](../tasks/00038-ambiguous-context.md) · [Experiment](../dev/ambiguous_context.py) · [Frozen references](../dev/split_effects.py) · [Reproduce](Makefile)

**The order of two earlier events raised accuracy from 50% to 67.99%
when the same edit could produce two different boards.** The best
possible accuracy given the noisy cue was 68.08%. Both seeds passed
the planned test. The learner also changed its choice on every one
of the 389 strings for which that order conveyed no information.

[Interactive comparison](/home/user/data/research/column/exp_00047/001_context/comparison.html) · [Census](/home/user/data/research/column/exp_00047/census.log) · [Scores](/home/user/data/research/column/exp_00047/001_context/summary.json) · [Choices and feedback](/home/user/data/research/column/exp_00047/001_context/evidence.json) · [Audit](/home/user/data/research/column/exp_00047/verify.log)

## One string, two histories

[C46](../00046-split-effects/README.md) allowed just one of these
histories in its generator. Adding `BAB` to `AB`, `BA`, `AAA` and
`AAB` makes both legal. The viewer opens on seed 1, string 644.
Both histories spell `BABAABAABAAAAAB` and execute the same moves.

| Reading | Groups with the requested interval highlighted | Earlier order that favors it on seed 1 |
|---|---|---|
| 1 | `BA BA AB [AAB AAA] AAB` | X then Y |
| 2 | `BAB AAB AAB [AAA AAB]` | Y then X |

Switch between **X → Y** and **Y → X**. Replacing groups 4–5 with
A, a clockwise quarter turn, gives a half turn under reading 1
and leaves the board unchanged under reading 2. Change the replacement
to B, a horizontal reflection. The two readings remove different moves
and now give identical boards. Either answer gets full credit.

## How much ambiguity matters

We enumerated every possible string of 14 or 15 moves made from five
to seven groups. We kept all strings with exactly two legal readings,
with equal prior probability for each. We counted the effects before
fitting the selector. Every comparison used the same raw string,
replacement and start, valid for both readings. Each of the six
operations combines A, B or a half turn with a width of two or three.
We checked the entire map of 36 board positions.

| Moves | One reading | Two readings | More than two | Common edits | Same interval | Shifted but equivalent | Conflicting boards |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 1,520 | 429 | 202 | 10,125 | 3,714 | 301 | 6,110 |
| 15 | 2,688 | 839 | 421 | 22,089 | 8,646 | 758 | 12,685 |

Of the 22,089 test edits, 9,404 (42.57%) worked either way. On the
other 12,685 a single answer without context can be correct for only
one of two equally likely histories. This gives an upper bound of
**50% on conflicts** and **71.29% overall** from the moves and edit
alone. These limits are exact for the constructed distribution.

## What the learner saw

We supplied the five-word vocabulary to every selector in the
controlled comparison. Each found both legal readings by matching
words to the raw input. We kept the six learned operations and
spelling weights of [C44](../00044-variable-count/README.md) Infer
frozen after 1,278 trials on each seed. Only ten new integers learned,
one weight per word for each order of the two earlier events.

The simulator made the earlier order informative on 450 of 839 test
strings. When the readings differed in their number of `BAB` groups,
X then Y favored the reading with more on seed 0 and fewer on seed 1.
Y then X favored the opposite. In either case the favored reading
was correct three times in four. On the other 389 strings the orders
had equal odds under either history. We supplied the observed order
as a two-valued input. The selector had to learn the association,
with no memory delay or need to discover this input representation.

Each seed received **429 practice trials**, one per 14-move string.
A trial used a random hidden reading and a uniformly random exploratory
choice. After committing, the learner got one common edit and one bit
saying whether the edited board matched. On a match the active row
gained the chosen word counts minus the alternative's counts. A miss
reversed that update. Both readings can pass on some edits, so the
bit can reinforce an arbitrary choice. The learner never received
the true grouping or the alternative board. The two edited boards differed on 273
practice trials on seed 0 and 269 on seed 1.

We then froze both rows. A reading scores the sum of its word weights,
including repetitions. Ties use the higher frozen C44 spelling product,
then canonical length order. The selector commits before seeing which
edit will be requested. Reversing candidate presentation left all
choices unchanged.

## Results on the 839 longer strings

We scored every common edit under each possible history with four
equally weighted cue draws per history. These eight cases integrate
the exact probabilities. They reuse the same string and edit.
The two seeds had opposite conventions and separate feedback draws
on the same string set. The following results held on each seed.

| Preceding order | Conflicts / 101,480 | Conflict accuracy | All edits | Exact reading |
|---|---:|---:|---:|---:|
| Observed | 68,992 | **67.99%** | **81.62%** | 63.35% |
| Hidden, both rows summed | 50,740 | 50.00% | 71.29% | 50.00% |
| Independent of the reading | 50,740 | 50.00% | 71.29% | 50.00% |
| Reversed at test | 32,488 | 32.01% | 60.96% | 36.65% |
| Maximum given the cue distribution | 69,092 | 68.08% | 81.67% | 63.41% |

All four conditions solved all 75,232 weighted agreement cases. The
upper bound combines 9,176 conflicts where the order is 75% reliable
and 3,509 where it is 50% reliable. Hiding or breaking the association
removed the gain. Swapping the order reversed it.

Of the 839 strings, **511 required the new word in both readings**
and lay outside C46's entire domain. On these, the selector reached
the conflict ceiling of 28,568/47,448 (60.21%) per seed versus 50%
hidden. It reached 40,424/54,032 (74.81%) on the other 328 strings.
Some of these were already familiar to the frozen spelling model.

For reference we also ran C46's original unrestricted twelve-spelling
search without context. On conflicts Mean and Best each reached 43.10%
on seed 0, and 44.42% and 45.26% respectively on seed 1. They can
choose a third, invalid reading. The hidden and independent controls
above isolate the effect of context with the same candidate choices.

## Where it failed

The following diagnostics came after scoring. The selector flipped
its answer with the order on **every** string, including all 389
uninformative ones. Those flips cannot help on average. Accuracy
alone cannot tell whether the learner recognizes its uncertainty.

The selector compares the two readings by differences in five word
counts. Out of 839 test inputs, **836 reused a difference already
seen during practice**. Only strings 591, 592 and 605 presented new
differences. On string 605, `BABAAABAAAABAAB`, both seeds favored
the less likely reading in each context. Its 25 conflicting edits
explain the entire 100-case gap to the ceiling. With just three
unfamiliar differences this is weak evidence for broader transfer.

Sorting the readings by their lengths also puts the one with more
`BAB` second on every informative test string. A rule that mapped
each cue to a fixed rank in that ordering could reach the ceiling.
The implementation uses word frequencies and is insensitive to
presentation order, but this task cannot establish that it learned
which specific word carries the signal.

## Checks and next test

Run `make test verify` here against the existing archive or
`make run verify OUT=/tmp/c47-fresh` with a new directory and
`~/data/research/column/exp_00044/001_variable/` present. CPU Python
3.12.3. All 11 targeted tests passed. The [independent verifier](../dev/verify_ambiguous_context.py)
scanned all binary strings of both lengths, replayed every update,
enumerated the unrestricted splits with exact fractions and scored
every weighted case using grid coordinates. A [repeat](/home/user/data/research/column/exp_00047/repeat.log)
matched the archives, viewer and checksums byte for byte. The
[browser checks](/home/user/data/research/column/exp_00047/browser.log)
covered 518 examples at each of three widths and all 44,178 paired
edit classifications across seeds. The closed exam remained sealed.

**Next proposal.** Test whether a learner can tell when the preceding
order is useful. Let it predict a probability for each reading from
past edit feedback. Compare with always trusting the cue at 75% and
always giving the two readings equal odds. Measure calibration on
conflicts separately for informative and neutral orders. Hold out
entire patterns of word-count differences to check for reuse beyond
familiar combinations.
