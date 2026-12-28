# F00128 · Does automatic branching work on a wholly new style?

**Plan · 28 December 2026** · [Report](../00128-first-shakespeare/README.md)

[F125](00113-rolling-loss.md)'s original Rolling trajectories
passed on six mixtures. Repeat pending. Those learners had
seen both styles earlier. Could the same mechanism also
protect a skill learned from scratch at the first encounter?

## Two new initializations

Train two independent 562,176-parameter models from random
initialization, seeds 2702 and 2703. Each gets exactly the
first 32,768 GPT-3.5 TinyStories passages from F109 in order,
one update per 128 targets. Use exactly the same training
step from F121, AdamW at effective 0.0001 with norm clip 1.
No previous checkpoint, saved optimizer, teacher, rehearsal,
schedule tuning or other pretraining. Save model and moments
and audit pre-update predictions. Screen against the new
practice and tests for any shared 48-byte passage fragments.
No model sees Shakespeare before the mixture during training.
Only open frozen probes are used for evaluation. No feedback
from tests and no closed exam.

## Repeat the same intervention

With each new history run F125 Fresh and its matched
all-story control. The archived order is held fixed, with
4,068 ordinary stories before the 8,192 mixed passages
(2,048 Shakespeare) and 4,124 more stories. Do not change
the detector or learner. The earlier SG and GS results
are descriptive references. They differ in more than prior
exposure to Shakespeare and do not isolate familiarity.

Compare Single, Permanent, Loss and Rolling under each seed
and monitor both alarms without acting on the all-story
control. Start a fresh 256 + 32 observation window after
pretraining as in F125. No source identities, announcements
or past experts. After promotion use both forecasts with
equal initial shares on each 96-target suffix and update
shares after each character. Only the better predictor of all
128 targets gets the example. Count all live forecasts, the
pretraining cost separately, actual updates, switches, fixed
and live loss on each style, opening and closing 256
Shakespeare examples, controls and first crossings.

## Decision before training

Use the same six checkpoints as F125 Fresh. Keep all F125
0.03 bits per character limits and one-sided costs, evaluated
separately by seed and rule. No alert on ordinary controls or
before arrival, then promote within 128. At least 0.03 gain
on Shakespeare from just before the mix to its end, at most
0.03 lost during return and stories within +0.03 of pre-mix
at both endpoints. Beat Single on final Shakespeare by 0.03
with at most 0.03 final cost on stories. Match Permanent on
both final tests within +0.03. Also match both on each live
mixture component, the whole mix and the return within +0.03.
Credit savings only with all gates passed and fewer evaluation
stream forecasts than Permanent. Require both seeds for a
positive result. If both clocks work here, the phase used
is the same one where both worked in the F125 original.

Stop on wrong starts, shared training and test fragments,
assignment, chronology or budget mismatch, nonfinite scores
or failed reproduction. Precommit and repeat everything,
including pretraining. Verify independently against actual
predictions and retained states. This tests independent
initializations, with common passages, one stream order,
one model size and two styles.
