# F146 · Does log-linear attention still write stories after a longer fit?

**29 December 2026.** [F143](../00143-crossed/README.md) changed
channel connectivity and attention together. Both Cross starts beat
Dense after 19.7M bytes. The dense reader was still learning, and Local
did slightly better than Cross. Compare much longer training and inspect
actual completions. [F144](../00144-graph/README.md) qualifies graph
capture. Wall time must include each new batch.

## Primary decision

Use F143's four-layer byte readers trained from scratch, 8 × 2,048
targets per update, same random starts 1461 and 1462 within shape.
After **100,000 updates** (1,638,400,000 target bytes per fit), compare
Cross against full Dense on held next-byte cross entropy in bits.
Call quality close at equal data if both differences are at most
+0.05 bits/byte (3.53% byte perplexity), and require the same test
at equal time before recommending substitution on speed grounds.
This is a practical tighter margin than the short pilot's +0.20.
Report results in both directions, including if Cross looks worse.
Use paired resampling of 32 consecutive held rows per block (2,000
resamples, seed 146) for conditional intervals. Report seeds separately.
Intervals describe held text variation, not variation between fits.
No semantic or human-equivalence claim from likelihood.

Train these two first. Use the same 4090 for all runs and reverse
the pair order on start two. Then test controls, in pairs of starts
as time permits. Give each completed control the identical schedule.

| Reader | Width | Projections | History |
|---|---:|---|---|
| Dense | 256 | full | all causal bytes |
| Cross | 256 | crossed | recent and pooled |
| Tree | 256 | full | recent and pooled |
| Exact | 256 | crossed | all causal bytes |
| Local | 256 | crossed | recent only with empty remote slots |
| Small | 192 | full | all causal bytes |

Tree and Exact separate channel and context effects. Local checks the
value of summaries with retraining. Small tests reducing width alone.
No changes to the architecture or learned positions. Grouped readers
share initial weights, as do Dense and Tree. Keep F143's one tied
256-byte table, sinusoidal positions, BF16 Flash attention and FP32
parameters. Capture both arms with the same F144 optimizer, starting
from freshly reset moments. Clip at 1, fused AdamW, decay .05, betas
.9 and .95. Warm up linearly for 1,000 steps to .0015, hold through
70,000 then cosine to .00015. No per-arm tuning.

Measure actual elapsed training in synchronized batches of 100 steps.
Include device data gathering, copies, rate changes and optimizer work.
Exclude common preprocessing, evaluation, graph construction, checkpoints
and idle gaps. Save the first checkpoint reaching **360 seconds** of
training. For a valid equal-time comparison require both are before
decay and overshoot by at most two seconds. If either fails, compare
at the latest shared 60-second multiple satisfying both conditions,
using snapshots each minute through step 70,000. Report the exposure
difference and score each at that clock. This is an intermediate
comparison under constant learning rate, not a time-to-convergence
claim. Also measure time to the first common validation milestone
of 1.5 bits/byte at the scheduled checks.

## Data and controls

Use local TinyStories JSON, only stripped story text in UTF-8, separated
by two line feeds. Never include instruction, source or summary.
Reserve data00 for validation and data49 for reporting. Include the
first 256 and 4,096 full 2,048-byte target rows respectively, in file
order. Consume whole documents until each split is long enough. Draw
training from data02 through data48 in order until enough bytes are
available. Keep the first occurrence of each whitespace-normalized,
case-folded story across splits, reserving validation then report
before training. Reject duplicate target blocks across splits. This
does not exclude similar stories. Log source and derived checksums.
Reorder complete training rows with a fixed permutation per seed.
Adjacent rows share the last target as the next input byte. No repeated
target positions. All models receive exactly the same bytes per seed.
Use only open data. Keep the closed exam sealed.

Verify correct byte shifts and counts, recover all held targets from
oracle logits and reject a rotated byte. Require a count-based bigram
better than uniform by at least three bits and a uniform readout at
eight. Check at least three future edits per architecture including
boundaries. Recheck graph vs eager on actual batches for all shapes
and variants, counting optimizer steps and requiring less than 2%
relative parameter displacement error after eight steps. Reject any
nonfinite value, mismatched inputs or changed sources. Repair upstream
failures and repeat admission before learning. Verify saved scores
independently from the trained weights.

## Reading the outputs

Evaluate validation at steps 0, 500, 1,200, 3k, 6k, 10k and every
10k after that. Evaluate report data at the matched clock and 100k
without choosing a checkpoint by its loss. Also report top-one byte
accuracy, first 16 positions of each 128-byte block and the change
from erasing remote means on the final Cross and Tree. Score paired
losses at identical positions. Check final model decoding against
parallel logits. Sample one continuation per prompt per start for each
primary model at temperature .8 with a fixed seed by prompt, up to
720 new bytes or the first double newline. No rerolls or filtering.
Use exactly these prompts and include full uncurated output. Generation
and scoring are separate. Inspect repetitions, whether the prompt is
followed and whether characters and events remain consistent.

- Once upon a time, a little
- Mia lost her red ball. She looked under the
- Tom had two apples. He gave one to his sister. Now
- The little blue bird could not fly because
- "Please do not open the box," Mom said.
- It was raining, so Ben and Lily
- The dog was afraid of the dark. One night
- Sam wanted to help his friend, but

Stop a fit on nonfinite values or validation above the bigram at 10k.
If Dense fails, do not judge the candidate against it. Save recovery
state at intervals. No more than two starts per model. Begin a control
pair only if both are projected to fit before 11:25 UTC, leaving time
for audits and publication. Finish as incomplete if primary comparisons
cannot be recovered within the six-hour limit. Record any omission.
