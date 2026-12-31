# F525 · Can a second predictor learn when to search?

The [F521](../00521-recsa-trigger/README.md) name-mass cutoff
called 1,000 times and missed 36 of 88 useful opportunities even
with a hard switch. Blending was especially costly on top choices.
Can we detect an imminent return to a person from the visible words
alone? Separate a better use of the call budget from spending more.

## One small predictor

Train on the earlier [F441](../00441-recsa-locate/README.md) training
pairs. For positives take 32 tokens immediately before the second
mention. Use 131,072 such samples. For every positive draw seven
unlabeled prefixes from a separate ordinary stretch of F257 training
IDs [330M,348M). A random prefix can also need recall. The task is to
discriminate the two sampling distributions. Keep the original
subwords including earlier names. The caller sees neither the earlier
memory nor its position. The final token of every input is visible
before prediction. Do not train on reports, edited prompts, age labels
or answer choices.

Start from F441's frozen 256-wide word table. Fit a fresh 128-wide
projection, positional vectors, two of its two-head Transformer blocks
and a linear logit from the final state. One epoch, 4,096 updates of
256 with binary cross entropy and AdamW. Peak .0003 with 128-step
warmup and cosine decay to one tenth. Clip norm at one, seed 5251.
Check after 512, 2,048 and 4,096, without checkpoint selection.
Stop for nonfinite values or if the score at 2,048 ranks a held-out
positive above a random prefix less than 60% of the time. These
4,096 held-out positives come after the training positives as in F441.
This easy control must pass before attributing downstream failures to
the test distribution.

## Policies and calibration

Choose each cutoff at the 87th percentile (strictly greater) on
the last 128 predictions from 128 disjoint 16K windows in a separate
training stretch starting at 348M. This aims at 13% with a margin
under the 15% safety limit. Provide identical observed history and
take the F521 Group forecast in full on calls. Otherwise leave Age4
unchanged. Compare **Learned**, **Mass** (Age4 name probability),
and F521 **Switch** (.10 fixed). Show what happens when cutting
the learned model's input off from the examples by rotating its
outputs by half a window or half the stories, preserving edit pairs.
This displaced control is for diagnosis only. Report actual calls,
including any mismatch between Mass and Learned.

## Qualification and decision

Verify F257 text, F441 checkpoint and sampling spans, F516 inputs
and F521 raw logits including full-vocabulary hits. Require 88 and
31 interrupted successes in the two measures for Always, 295 and
154 intact for Age4, 52 interrupted wins for Switch, 588 ordinary
names and 90 missing spellings. Test both sides of the cutoff, an
optimizer step with unchanged word table, a suffix change and a known
positive and damaged control for scoring before admission. No closed exam.

Apply the F521 safety and retention decision unchanged. Require no
more than 15% calls on ordinary text, ≤.002 extra bits overall and
≤.05 on name-like IDs, with upper 95% bounds inside both margins.
Require ≥90% of the same pairs and both-first wins for both intact
and interrupted histories. Missed points are negative and uncertainty
alone inconclusive. Evaluate the learned detector first. Separately
test whether Learned gains at least five interrupted wins over Mass
with positive lower 95% bound, without losing more than five intact
wins or exceeding Mass by more than two percentage points in calls.
Use 5,000 whole-window (5211) and whole-story (5252) paired draws.
Keep every position, including non-names and absent sources.

Fit on GPU, save weights, exact samples and logits, rerun decisions
and calibration in a fresh process, audit independently on CPU.
These are open diagnostics with unchanged histories. The learned
gate reads the latest 32 tokens for every forecast. Charge these
separately from beam work.
