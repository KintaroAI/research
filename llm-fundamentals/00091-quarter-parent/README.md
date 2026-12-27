# F00091 · Can an older learner update once per four wins?

**Complete · Three of three returning story parents passed · 2026-12-27** · [Plan](../tasks/00078-quarter-parent.md) · [Code](../dev/quarter_parent.py) · [Makefile](Makefile)

**Taking one step per four wins by the returning story parent saved
377–383 of 1,024 optimizer steps.** Overall prediction cost rose
0.00683–0.00844 bits per character versus letting every winner learn.
Almost the entire cost fell on ordinary stories. Their share of the
stream was half, so their own losses were twice as large.

[Compare all 16 visits](/home/user/data/research/llm-fundamentals/exp_00091/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00091/summary.json)

## Keep the winner and reduce how often it learns

[F00089](../00089-parent-returns/README.md) showed that forcing an
update onto the runner-up sometimes damaged an absent skill. Here we
keep the same forecasts and choose whether the winner should learn.

Start with the same three learners after 512 excerpts of X. S is
Shakespeare, G is GPT-4 TinyStories and X is GPT-3.5 TinyStories with
a and e exchanged. The two letters in a start give the training order
before X. The parent is the learner whose copy joined the pair in X.
It had been the G specialist in three starts and the S specialist in
one. The algorithm uses the parent identity, with no access to the
specialism or source.

Alternate G and X for 16 visits of 64 excerpts with 128 targets
each. Carry prediction probabilities across the transition and all
visits. Each excerpt starts with one context character. All three
models forecast. The best on the completed excerpt can update at
0.0001. For the parent alone compare three rules.

- **Live** takes every win.
- **Skip** never updates the parent.
- **Quarter** takes wins 4, 8, 12 and so on. Keep the count across
  visits. On other parent wins no model or optimizer takes a step.

Live and Skip are the verified controls from F00089. The initial
states, shuffled streams, test probes and tie order are unchanged.
There is no replay within a trajectory.

## Results

These are Quarter scores before learning from each excerpt. Lower
is better. Cost is the difference from Live and gain is the reduction
from Skip over all returns. Worst test is the largest increase on any
of the five open tests since the start of these visits.

| Start | Parent steps / wins | Total steps | G | X | Overall | Cost | Gain | Worst test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2701 SG | 127 / 510 | 641 | 2.02779 | 2.10847 | 2.06813 | 0.00844 | 0.00549 | +0.00376 |
| 2701 GS | 125 / 502 | 647 | 2.00983 | 2.05561 | 2.03272 | 0.00754 | 0.00332 | −0.00341 |
| 2841 GS | 125 / 502 | 647 | 1.99385 | 1.97406 | 1.98396 | 0.00683 | 0.00393 | +0.00034 |
| 2841 SG, S absent | 0 / 2 | 1,022 | 1.95184 | 2.30959 | 2.13072 | 0.00000 | 0.00000 | +0.00768 |

Each G-parent case saved at least a third of the steps, cost at most
0.01 overall against Live, gained at least 0.003 against Skip and
kept every test within 0.03. The smallest margin over the benefit
target was just 0.00032. On G alone the extra cost against Live was
0.01369–0.01689. On X all differences from Live were below 0.00003
in magnitude. The average hides a real price for returning skills.

The S parent never reached four wins. Quarter matched Skip throughout.
With no return of its skill there was little budget to reclaim.

## Verification and limits

Run `make test run verify page` after F00089 and its inputs. All 28
tests passed. Checked parity with Skip through the prediction on
the fourth parent win or the last prediction if earlier. Verified
the update sequence, optimizer clocks and a full repeat of all four
trajectories including scores, weights, optimizer states and traces.
Checked 192 visit selections in the viewer.

The rate was chosen after seeing these passages in F00089. Several
starts share text and tests. All models still predict and unused
gradients can be computed. The savings count optimizer updates.
Runtime, energy and generalization to new corpora remain unmeasured.
