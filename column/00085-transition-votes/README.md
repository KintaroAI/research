# c/00085 · Can a lower cell learn from unreliable changes?

**Complete · 2026-12-28** · Source `c/00085` (`38b02d83`) · [Plan](../tasks/00076-transition-votes.md) · [Runner](../dev/transition_votes.py) · [Reproduce](Makefile)

**Fit the changes directly when several inputs can flip.** At two
flips per step this recovered 27 of 32 lower rules. Accumulating
the same change reports recovered one. Frozen upper mistakes
fell from 8,208 to 2,266 in 16,384 answers. All four layouts
improved, but just one reached the planned transfer standard.
At four flips recovery fell to 15 rules.

With one flip, accumulating was better during practice. Both
methods finished perfectly. The choice depends on how reliably
the environment isolates changes.

[Inspect each layout and refit](/home/user/data/research/column/exp_00085/001_transition_votes/comparison.html) · [Scores](/home/user/data/research/column/exp_00085/001_transition_votes/summary.json) · [Histories](/home/user/data/research/column/exp_00085/001_transition_votes/evidence.json)

## What makes a change ambiguous?

Reuse [C84](../00084-relative-messages/README.md) layouts
8401–8404 with the [C80](../00080-local-readiness/README.md)
upper XOR readers and message positions already learned. Eight
empty lower cells must each find a hidden pair among 24 bits and
learn XOR or XNOR with a random sign. They get **no lower
labels**. Start with the same random vector, then flip one,
two or four uniformly sampled distinct bits each step for 1,023
steps. Use the same 16 fresh distractors at each matched step.

After both layers predict, each upper reader derives its true
answer from its guess and a correctness bit. Send both lower
endpoints its first answer, then whether it changed. Use the
first answers immediately for C84's two rounds of sign agreement
and a closure check over the learned edges. Flip outgoing guesses
accordingly from scene two. On one flip, Integrated matched
C84's entire pair history. Earlier agreement reduced live upper
errors from 16,358 to 2,042.

A lower cell infers a toggle when **both** readers change.
It will miss its own change if either neighbor also changes.
If both neighbors change and the cell stays still, it infers
a false toggle. The cell and its two neighbors in a learned
cycle use three disjoint input pairs. Enumerating possible
flip sets gives the error rates below.

| Flips | Expected toggle errors | False | Missed | Wrong cumulative targets |
|---:|---:|---:|---:|---:|
| 1 | 0/24 | 0 | 0 | 0 |
| 2 | 12/276 | 500 | 950 | 16,004 |
| 4 | 1,992/10,626 | 1,997 | 4,063 | 16,266 |

False and missed counts cover 32,736 transitions per row.
One wrong toggle reverses every cumulative target until another
error cancels it. At two flips, 4.4% wrong toggles spoiled
48.8% of 32,768 targets.

## Two ways to use the reports

Both methods count simultaneous input changes and inferred
toggles to rank senders. Each cell checks two of six active
pairs each scene. Revise the four senders every 128 scenes
through 896, protecting fully observed, consistent leaders
from 256. Keep checking after local readiness.

- **Integrated** toggles a private target starting at zero
  and votes for that target on the current input pattern.
- **Transitions** scores the change each possible two-input
  function predicts between the previous and current pattern.
  Ten functions depend on both inputs. Complements predict
  identical changes, leaving five disagreement counts per pair.
  Orient each function to zero on its pattern at **scene one**,
  even for a later entrant. Predict entries on which all
  minimum-error fits agree. Both learners use zero on ties.

Keep C84's priority and demotion rules, using each fit's own
minimum disagreement count. For Transitions, both endpoints
of a checked change count toward pattern coverage. Require all
four patterns, an unambiguous table and no contradictions for
support. Readiness additionally requires 32 checks.

## Live and frozen outcomes

| Flips | Method | Live errors | Last 256 | Upper test errors | Lower errors | Rules | Paths | Joint swaps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Integrated | 2,042 | 0 | 0 | 0 | 32 | 32 | 8,192 |
| 1 | Transitions | 4,502 | 0 | 0 | 0 | 32 | 32 | 8,192 |
| 2 | Integrated | 16,124 | 4,034 | 8,208 | 7,680 | 1 | 0 | 1,881 |
| 2 | Transitions | 12,040 | 2,514 | 2,266 | 1,133 | 27 | 22 | 6,453 |
| 4 | Integrated | 16,438 | 4,224 | 8,476 | 7,713 | 1 | 0 | 1,839 |
| 4 | Transitions | 15,348 | 3,596 | 6,134 | 4,360 | 15 | 8 | 3,526 |

Live upper errors are out of 32,768, the final 256 scenes
out of 8,192. Each layer has 16,384 frozen answers from
512 fresh fair inputs per layout outside all walks and C80
history. Lower rules and errors credit either common sign per
four-cell cycle. With one flip four cycles reversed all signs,
giving 8,192 literal disagreements and zero upper errors.
A path needs both exact lower rules with compatible signs.
Joint swaps require both answers right on 8,192 disagreements
with 512 donor scenes per layout. Replacing distractors alone
never changed a prediction.

Transitions won the [planned relative comparisons](../tasks/00076-transition-votes.md)
on live and frozen errors at two and four flips. **Absolute
performance remained unreliable.** At two flips, 8402 alone
passed the frozen limits. Even there, 572/2,048 late errors
exceeded 20%. No layout passed at four flips. Late errors on
8402 increased by 26 at four flips despite a full-run gain.

## Access, votes and selection

At two flips all intended pairs were available after scene 128.
At four flips 29 were, then all 32 after scene 256. Refit both
objectives offline using exactly the checks on each retained
intended pair since its latest admission. Count matches to the
full relative table at the first scene's sign. These counts
use the intended pair for diagnosis only.

| Flips | Whose checks | Checks | Integrated fits | Transition fits | Exact leaders in that run |
|---:|---|---:|---:|---:|---:|
| 2 | Integrated | 6,157 | 3 | 29 | 1 |
| 2 | Transitions | 17,247 | 4 | 29 | 27 |
| 4 | Integrated | 7,528 | 1 | 19 | 1 |
| 4 | Transitions | 10,412 | 1 | 16 | 15 |

At two flips direct fitting recovered 29 tables even on
Integrated's shorter histories. On Transitions' own histories
two correct tables lost leadership and three were wrong. At
four flips **16 tables were wrong** and one correct table lost.
Changing the fit also changes which pairs receive later checks.
No leader met the zero-contradiction readiness test under
either noisy condition.

On clean walks, 1,827 of the 1,977 Transitions checks on
intended pairs during scenes 129–256 saw identical endpoints.
Every candidate function predicts no change there. Integrated
can learn from each repeated pattern. By 256 it had 27 exact
leaders against 12 for Transitions. All 32 were exact by 384
and 512 respectively. One Transitions leader falsely declared
readiness at 256 on 8402, L2. Continuing practice corrected it.
[Block counts and misses](/home/user/data/research/column/exp_00085/metrics.log) · [Pattern changes](/home/user/data/research/column/exp_00085/detail.log)

## Cost and scope

Per method and flip count across four layouts, 32,768 upper
reports, 65,536 endpoint deliveries, 128 six-bit sign packets
and 64 one-bit closure deliveries. Both used 65,536 lower
checks, 32,768 frozen upper reads, 786,432 ranking observations,
224 rankings, 192 support checks and 256 readiness checks.
The inherited C80 starts cost 65,536 labels and 183,296 pair
evaluations once.

Peak residency was 48 lower pair histories per layout. Both
keep previous inputs for ranking. Transitions also retains the
first 24 bits, shared locally in this implementation, and each
pair's initial pattern and four coverage flags. It uses five
counts per pair against eight for Integrated. It reads 65,536
extra previous patterns and 382, 819 or 819 initial patterns
at admission. Each four-layout Transitions run makes 327,680
change comparisons. Integrated scans ten functions three
times per update for minimum error, or 1,966,080 function
scores before support and readiness checks.

Training including logging took 2.26, 2.67 and 2.29 CPU
seconds for Integrated and 0.76, 0.76 and 0.76 for Transitions
at one, two and four flips. Python objects reachable from the
lower learners and local signaling state occupied roughly
51–56 kB and 36–40 kB respectively at block boundaries.
These are snapshots excluding logs and probes. Arithmetic,
storage layout and runtime are implementation dependent.
[Measurements](/home/user/data/research/column/exp_00085/001_transition_votes/resources.json)

The result depends on clean upper feedback, inherited XOR
readers, and structured walks. The four layouts
reuse earlier conditions. Evidence for the table fit is
stronger than evidence for readiness or reliable transfer.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `9f4a6e85` preceded
[implementation](/home/user/data/research/column/exp_00085/source.log).
Run `make run verify OUT=/tmp/c85-new` with pinned C80 and C84.
Self-review with [separate reconstruction](../dev/check_transition_votes.py)
[verified](/home/user/data/research/column/exp_00085/verify.log)
all 393,216 pair checks, 196,608 reports, sign messages,
refits, 491,520 probe forecasts and decisions. A [repeat](/home/user/data/research/column/exp_00085/compare.log)
matched histories, scores and viewer byte for byte. [Offline
Chromium](/home/user/data/research/column/exp_00085/browser.log)
checked 192 views at three widths.

The [82 focused tests](/home/user/data/research/column/exp_00085/tests-after.log)
passed. Separately, the legacy `column/dev` Makefile joins its
Python lines, letting the first comment hide later assertions.
[Restoring line breaks](/home/user/data/research/column/exp_00085/legacy.log)
exposed an unrelated output path assumption in test 7 and,
after creating that directory, a streaming separation failure
at Torch seed 0. This comparison uses neither legacy utility.
