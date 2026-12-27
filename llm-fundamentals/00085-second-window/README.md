# F00085 · Does a new learner take over from a different start?

**Complete · Both X orders passed · 2026-12-27** · [Plan](../tasks/00072-second-window.md) · [Code](../dev/second_window.py) · [Makefile](Makefile)

**The copy took 6,136 of 6,144 updates in both orders.** The worst
old-test increase was 0.00415 bits per character at the end. This
time one successful copy came from the Shakespeare learner. In both
orders the last excerpt alone would have chosen the same parent.

[Play the first 512 decisions together](/home/user/data/research/llm-fundamentals/exp_00085/branch-playback-v1.html) · [Inspect all 6,144](/home/user/data/research/llm-fundamentals/exp_00085/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00085/summary.json)

## A different pair and a different order of observations

Start with [F00067](../00067-second-opening/README.md)'s two trained
Transformers. Each pair started from seed 2841 and learned Shakespeare
(S) then GPT-4 TinyStories (G) or the reverse. The models have seen
neither the third source nor the new permutation in this trajectory.
Use the same GPT-3.5 TinyStories (H) and altered spelling (X) as
[F00082](../00082-copy-window/README.md). X exchanges every a and e
in inputs, targets and the new test. The permutation seed is now
2843. All four older open tests remain identical.

Continue the alarm from the whole paired history. The prediction
mixture, as in both controls, starts evenly at the start of this
third stream. It uses previous errors from then on, with total switch
probability 1/256 per character. Each separate test also starts
evenly. The training data have no task label. Each 128-target excerpt
earns one update at 0.0001, with no training replay.

## What a warning protected

Four consecutive high readings came after five X excerpts in both
orders. Neither H control triggered in 512. The recent four excerpts
favored Saved by 0.01588 and 0.18179 respectively. It was the S
learner in SG and the G learner in GS. Copy that learner including
its optimizer. Share forecast mass with the copy. After each excerpt
update just the best predictor. Exact ties favor the copy.

All scores are bits per character. Online includes each prediction
before learning from it. The old cost is the worst increase on four
older probes. The new gain is relative to the pair before training
on that spelling. H and X have different initial difficulty.

| Order | Condition at 512 | Live updates | Saved updates | Copy updates | Online | Old cost | New gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | H, two | 512 | 0 | — | 1.90470 | 0.03368 | 0.07874 |
| SG | X, two | 5 | 507 | — | 2.70541 | 0.33607 | 1.19800 |
| SG | X, three | 5 | 3 | 504 | 2.71264 | 0.00134 | 1.19501 |
| GS | H, two | 2 | 510 | — | 1.93130 | 0.01778 | 0.06358 |
| GS | X, two | 3 | 509 | — | 2.37640 | 0.47626 | 1.56780 |
| GS | X, three | 3 | 5 | 504 | 2.37763 | 0.00427 | 1.56690 |

The SG H control exceeds 0.03 at 512 despite the quiet alarm. This
is a short false-alarm check and provides no 6,144 H result. With
the old pair alone on X, SG lost its Shakespeare skill. GS lost
stories. Adding a third learner cost only 0.00299 and 0.00091 extra
on the X test at 512 while protecting the original skills.

| Order | Excerpts | Copy updates | Online | Old cost | New gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2,048 | 2,040 | 2.34474 | 0.00149 | 1.47573 |
| SG | 6,144 | 6,136 | 2.09594 | 0.00154 | 1.70410 |
| GS | 2,048 | 2,040 | 2.04379 | 0.00428 | 1.69858 |
| GS | 6,144 | 6,136 | 1.91191 | 0.00415 | 1.77521 |

At the end the SG parent scored 2.64530 on S. Its copy scored
3.77693 on S and 1.89520 on X. The GS parent scored 1.99819 on G.
Its copy scored 3.63211 on G and 1.82949 on X.

## An unexpected equivalence

The [playback exporter](../dev/branch_playback.py) checks all six
available copy trajectories from F00081, F00082 and F00085 against
their matched two-learner controls. This is a post-score diagnostic.

- The first copy win was an exact tie with its parent every time.
  In these two runs it happened at excerpts six and seven.
- No copied parent updated again through 512. In F00085 the count
  stayed at zero through 6,144.
- Count the copy's updates as its parent's. Every one of the 512
  training assignments then matches the two-learner run. At 512
  both evolving models have identical weight hashes and update clocks
  to that run. The untouched parent's hash is unchanged from the split.

The system effectively kept a backup available for prediction. That
explains why protecting the right learner mattered. The experiment
does not establish that a third **trainable** competitor added value
over a frozen backup. Bring earlier material back to test that.
The extra learner costs 50% more parameters and forecasts per target.
The longer window selected a different parent only once across these
four starts, on the original case used to design it.

## Reproduction

Run `make test run verify page playback` with F00067, F00074, F00081
and F00082 available. All 28 tests passed. The controls and both
complete continuations repeated exactly. The audit checks all
pre-copy losses, parent choices, screen timing, weights, optimizers,
clocks and scores. The viewer passed 272 block selections. The
playback passed 360 panel checks and playback controls at four widths.

[Backup checks](/home/user/data/research/llm-fundamentals/exp_00085/backup.json) · [Window definition](../tasks/00069-copy-window.md)

One artificial spelling conflict, reused tests and related training
material. This repeat changes both initial weights and passage order,
so it cannot isolate their separate effects.
