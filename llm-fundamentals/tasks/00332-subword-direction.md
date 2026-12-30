# F344 · Can the masked forecast tell past from future?

**Frozen models · open text · 30 December 2026**

[F332](../00332-subword-align/README.md) recognized 52.23% of hidden
partners among eight alternatives. The seven alternatives were from
other passages. A predictor could score well by representing the topic
and ignoring which way time runs. Force both candidates to be equally
close to the visible span.

## One pair on either side

Use the 2,048 open 64-ID passages, recovered predictions, individually
encoded live subtrees and actual teacher outputs from F327 and F332.
Keep only windows whose raw bytes contain no blank line, discarding
potential story seams without consulting models. Consecutive candidate
windows start 768 IDs apart. Do not assert story independence.

Write each passage as four successive pieces A B C D of 16 subwords each.
For B choose between the **previous A** and the following C.
For C choose between the **next D** and the previous B. Score cosine
similarity to the frozen teacher targets used for F332's original report.
Re-evaluate the exact same B and C with the direction request flipped
by swapping the two rows before the predictor, then swapping its
answers back. Under the changed request A and D are now wrong.
Report accuracy under the trained and reversed requests, correct on
both for each query, and the fraction of strict preference changes.
Split ties and report them. Do not measure only preference for the
outer span, which can be learned from how a passage begins.

Test F332 Mixed first. Reopen Sibling, Copy and Paired as diagnostics
under exactly the same procedure. Only Sibling and Mixed trained the
direction and prediction parameters. Report a direction-free baseline
using the visible teacher entry itself. Include a two-way different-record
test from the original groups of eight, comparing against the next
record cyclically, and a near versus distant test (A chooses B over D,
D chooses C over A). Keep all candidate denominators comparable.
A high score here is evidence of a local directional signal. It could
come from punctuation, lexical patterns or positions in stock phrases.

## Admission and analysis

Require exact prediction replay on all rows from the original frozen
weights and equality of the F332 eight-way forecasts with a CPU
recount. Require at least 1,000 whole windows after the blank-line
filter. Verify direction changes leave the visible key, reordered
input and teacher targets fixed. Check perfect, direction-blind and
reversed synthetic cases, ties and denominators. Test decision boundaries.
Use the same 3090 as F332. No training. Stop on mismatch or after
45 minutes per stage.

Require Mixed accuracy averaged over original and reversed requests
of at least 60%, both original and reversed over 50%, and both left
and right over 50%. Require correct on both requests above 20%.
For the joint gate require a positive lower 95% paired bound on
balanced accuracy over 50%, Copy and Paired. Bootstrap the original
256 groups of eight records with 5,000 draws and retain each record's
two visible spans together. Separate negative point misses from
inconclusive interval misses. Compare to Sibling separately with a
paired interval. A narrow local test cannot show correct generation.
Replay saved inputs and independently recount all scores on CPU.

## Qualification correction before any comparison

The first input check in the original plan (commit 6e22ffdd) stopped
with only 82 windows containing no newline. The data use single newlines
inside a story, including paragraph breaks. Use F257's actual delimiter,
two consecutive line feeds in the decoded bytes, even across token
boundaries. This leaves 1,348 possible windows. Retain the minimum 1,000
and all original controls and outcome criteria. No model was scored
during the failed check. Keep its log and rerun setup from scratch.
