# c/00034 · Which four connections should survive?

**Complete · 2026-12-27** · Source `c/00034` (`bef5681f`) · [Plan](../tasks/00025-four-links.md) · [Model](../dev/four_links.py) · [Reproduce](Makefile)

**Four places were enough for both originals and their copies in all 32
visible lists.** Adjusted and Raw chose exactly the same senders and made
**105 errors in 8,192 predictions** after copies diverged. Their final
frozen test on fresh independent inputs had **zero errors**. With six
places in [C32](../00032-learned-neighbors/README.md), the same rankings
made 130 and 136 live errors and each missed 66 frozen predictions.

The smaller list removed every rhythm decoy even under ordinary ranking.
This leaves the value of background correction under scarcity unresolved.
The entire 66-error difference on the final test came from one receiver.
Wide early exploration still made fewer lifetime mistakes at 3.6 times
the pair calls.

[Compare four and six on the same scene](/home/user/data/research/column/exp_00034/001_four_links/comparison.html) · [Summary](/home/user/data/research/column/exp_00034/001_four_links/summary.json) · [Votes and ranks](/home/user/data/research/column/exp_00034/001_four_links/evidence.json) · [CPU](/home/user/data/research/column/exp_00034/001_four_links/cpu.json)

## A late switch explains the final gap

Open the viewer at **3201 · visible · flips**, receiver **3**. Its true
inputs are senders 6 and 17. Their copies are 20 and 19. With six slots,
Adjusted also keeps 7 and 23. Raw keeps rhythm decoys 15 and 10. All four
histories contain the true pair, so access to it alone cannot explain
the difference.

After a corrupt report on scene 608 both six-slot versions move from
pair 6 and 17 to 6 and 19. The four-slot versions stay with 6 and 17
throughout scenes 385–640. At scene **625**, sender 6 is on, sender 17
is off and its copy 19 is on. Both six-slot versions predict one and the
four-slot versions predict zero, the correct answer. Both six-slot versions
finish on 6 and 19. Their 66 mistakes each on the final independent
test all belong to this receiver. This is a trace of what happened.
Other differences in earlier competition may have affected the switch.

## One change to C32

Eight receivers each predict the AND of two originals. The population
contains eight originals, eight initially perfect copies and eight
signals strongly driven by a common rhythm. A hidden control uses
a separate inaccessible set of originals under the same rhythm.
The receiver predicts first, then reconstructs a binary target from
its guess and one bit of correctness feedback. Compare clean reports
with six corruptions per receiver. Score every answer against clean truth.

Reuse seeds 3201 and 3202, every layout, example, corruption, permutation
and probe from C32. The two feedback conditions share examples. For
the first 128 scenes all 276 pairs can compete. Then restrict each
receiver to four senders (six candidate pairs) in place of C32's six
senders (15 candidate pairs). Keep ballots and [Reserve](../dev/error_reserve.py)
updates for surviving pairs. After 256 more scenes copies begin varying
independently, without warning. Score the next 256 predictions per
receiver, ending at 640. The rhythm continues throughout training.

- **Adjusted** ranks by absolute association with the reported target
  within high and low population activity, excluding the sender itself.
  **Raw** pools both groups. Each score sums group size times absolute
  covariance. Lower sender ID wins a tie.
- **Fixed** keeps the first four of each original unsorted random draw
  of six. This preserves the later random choices. **Shuffled** transfers
  Adjusted lists between receivers, preserving each sender's degree.
- **Open** keeps all 276 pairs. Like the four restricted arms it checks
  the leader and one challenger every step. **Wide** keeps all pairs,
  spending the sorting allowance on 28 checks per step for the first 128,
  then two. Both reproduced their C32 trajectories exactly.

## What did the rankings change?

At four slots the rankings retained all 64 original inputs and all 64
corresponding copies across the 32 visible receiver lists. Every list
had a strict gap between ranks four and five. The smallest was 0.6875
for Raw and 5.046875 for Adjusted, on different score scales. C32's 64
Raw rhythm decoys occupied ranks five and six. None displaced an original.
An original and its exact copy always tie during this wiring window.
A tighter cutoff can therefore decide between them by sender ID alone.

Live errors per 2,048 visible observations in each condition. Frozen
columns use 2,048 fresh independent observations per condition after
training, with copies still separate and the rhythm removed.

| Seed | Flips | Four, both | Six Adjusted | Six Raw | Four frozen, both | Six frozen, both |
|---|---:|---:|---:|---:|---:|---:|
| 3201 | 0 | 30 | 24 | 33 | 0 | 0 |
| 3201 | 6 | 32 | 42 | 42 | 0 | 66 |
| 3202 | 0 | 14 | 26 | 27 | 0 | 0 |
| 3202 | 6 | 29 | 38 | 34 | 0 | 0 |

Restricting to four helped live Adjusted errors in three of four
conditions. Both rankings used a copied input at the break on 22/32
receivers. All ten clean copy users settled on the exact original
AND within 2–46 updates. The twelve exposed to flips took 2–234.
This counts through the last time the pair or its table was wrong.
Receiver 7 on 3201 with flips first used the correct pair at 405,
switched away at 583 and returned at 619. A stable endpoint can hide
a long interruption.

## Controls, budgets and the original decision

Visible errors across 4,096 predictions before wiring, 8,192 during
acquisition, 8,192 after the break and 20,480 over the full stream.
The last two columns count errors on the same post-break examples
when both Adjusted and its competitor had strict votes.

| Arm | First 128 | Next 256 | Last 256 | Lifetime | Both strict | Adjusted | Competitor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw and Adjusted | 1,017 | 32 | 105 | 1,154 | 8,192 | 105 | 105 |
| Fixed | 1,017 | 1,775 | 1,828 | 4,620 | 8,189 | 105 | 1,826 |
| Shuffled | 1,017 | 2,074 | 2,317 | 5,408 | 8,186 | 104 | 2,314 |
| Open | 1,017 | 1,429 | 1,867 | 4,313 | 6,986 | 78 | 1,405 |
| Wide | 581 | 13 | 368 | 962 | 8,182 | 105 | 365 |

Frozen visible errors per 8,192 forecasts per column at **384 → 640**
without any test-time updates. Aligned rhythm restores the original
distribution. Fair replaces the rhythm with independent fair inputs.
The four probes use matched random draws.

| Arm | Aligned rhythm | Aligned fair | Broken rhythm | Broken fair |
|---|---:|---:|---:|---:|
| Raw and Adjusted | 0 → 0 | 0 → 0 | 1,395 → 0 | 1,709 → 0 |
| Fixed | 1,698 → 1,732 | 2,283 → 2,242 | 1,976 → 1,965 | 2,570 → 2,514 |
| Shuffled | 2,074 → 2,089 | 2,265 → 2,284 | 2,274 → 2,428 | 2,593 → 2,700 |
| Open | 892 → 1,474 | 900 → 1,741 | 2,047 → 1,429 | 2,286 → 1,724 |
| Wide | 0 → 129 | 0 → 139 | 1,424 → 146 | 1,773 → 174 |

The [strict criterion](../tasks/00025-four-links.md#decision-and-stop)
passed against Fixed, Shuffled and Open separately for every seed and
noise dose on live, common strict and final broken fair tests. It failed
against Wide because of three final ties at zero and against Raw because
of identical visible histories. Neither ranking lost a useful pair.
The claim that background correction saves scarce places remains untested.

For each 640-step condition the five standard methods each update
24,576 sender counts and make 10,240 pair calls. Both rankings are
computed even where ignored. Wide skips sorting and makes 36,864 pair
calls. This deliberately generous budget gives it an extra pair update
per sender count and two further checks per receiver per early scene.
CPU seconds across all eight conditions were 3.01 Adjusted, 2.99 Raw,
2.72 Fixed, 2.95 Shuffled, 4.19 Open and 9.81 Wide, including ranking and
logging but excluding probes and file writes. There is no exact
runtime-matched comparison to Wide.

## When the true inputs are hidden

Every method predicts on every scene. A hypothetical refusal flags
a demoted leader or a tied or unseen entry. Substituting the receiver's
historical majority would save some mistakes and introduce others.
Counts below cover 8,192 live predictions in each visibility condition.
Neither substitution nor refusal contributed to any reported score.

| Arm | Visible flags | Visible saved / lost | Hidden errors | Hidden flags | Hidden saved / lost |
|---|---:|---:|---:|---:|---:|
| Adjusted | 0 | 0 / 0 | 2,455 | 8,192 | 870 / 1,009 |
| Raw | 0 | 0 / 0 | 2,087 | 8,192 | 1,633 / 2,140 |
| Fixed | 8,033 | 900 / 1,567 | 2,281 | 8,192 | 1,246 / 1,559 |
| Shuffled | 8,192 | 881 / 1,076 | 2,466 | 8,192 | 914 / 1,042 |
| Open | 1,206 | 0 / 0 | 2,546 | 1,504 | 0 / 0 |
| Wide | 10 | 0 / 0 | 2,354 | 3,811 | 577 / 682 |

Raw filled all 128 hidden-input slots with rhythm decoys. The common
rhythm predicts the probability of the target. On fresh hidden inputs
with separate copies, removing the rhythm raised Raw's final errors
from 2,078 to 3,208 and Adjusted's from 2,517 to 2,839.

## Reproduction and limits

CPU, Python 3.12.3, standard library. From this folder run
`make test run page verify OUT=/tmp/c34-new` using a fresh path.
The Makefile's BASE points at the C32 archive. To recreate that input
run `make run verify` in [C32](../00032-learned-neighbors/Makefile)
with a new OUT path, then pass that path as BASE here.

Thirteen tests passed. The [audit](../dev/check_four_links.py) uses
the [C32 independent recount](../dev/check_learned_neighbors.py) to
regenerate examples, ranks, messages and ballots. It checked 704,512
messages, 245,760 live and 786,432 frozen answers. Repeating the run
reproduced the summary, evidence and viewer byte for byte. CPU times
vary. Chromium checked all 64 stream and receiver combinations at five
widths from 320 to 1,280 pixels. The closed exam stayed sealed.

This comparison reused two seeds and a fixed AND rule with a supplied
wiring time. To make a decoy compete with a useful input, a future test
could weaken the association of one independent source with the target
while keeping four slots. Track which signal was actually displaced.
