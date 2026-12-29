# F221 · Do positions or preceding stories change recall?

[Earlier placements](../00217-prompt-shift/README.md) · [Native readers](../00202-branch-long/README.md)
· [Requested reads](../00219-native-retry/README.md)

In the F217 opening checks the older F157 Dense readers recovered
106 and 103 of 128 far pairs after moving both mentions 6,144
bytes later, compared with 33 and 41 in F212. The name gap was
unchanged. How much of that gain can the position signal **alone**
produce? Does the Key result from F202 change too?

## Three views of the same 256 stories

Use F202 Dense and Key on both starts with their original normalized
Q/K and frozen 100,000-update parameters. Use the F195 8,192-byte
native shape with 128 medium and 128 far cases. Keep right padding,
variant order and shared name spellings. All earlier and later
influences are computed on the same stories.

1. Early uses the F202 position signal and history.
2. Phase adds 6,144 to the sinusoid table index for every position.
   Observed bytes and attention geometry stay at the beginning.
   Every actual candidate letter is within the original table range
   0–8191. Only right padding can be outside the training region.
3. Late uses F217's 6,144-byte prefixes and normal positions. The
   story starting after each prefix gets exactly the same position
   vectors as in Phase. The geometry and preceding text both
   change. Retain all possible earlier matches and distractors.

Use identical 8192-byte batches throughout. All three variants
use the native causal attention, no requests or additional tokens.
No learned index, gradients or replay. This is a decomposition in
one order. Late minus Phase includes position in the block tree,
available history and the number of contributing keys. It cannot
distinguish those effects. We deliberately avoid resets that
duplicate positions or put the input at negative coordinates.

## Decision and controls

Primary on Dense far. Require at least 80 wins on Late and 20
additional wins versus Early on each seed to qualify the phenomenon.
Test whether Phase gives at least 80% of that added paired count
and a strictly positive lower bound for Phase minus Early on
each seed. If qualified but either start misses, the position
signal alone is insufficient by this test. If qualification fails
on either, the explanation is inconclusive. Report all three paired
contrasts for both gaps with 5,000 paired story draws (seed 221),
including gains and losses in individual pairs. Report correct
name probabilities as mean costs in bits as well as influence and
accuracy. Score preceding logits for every candidate letter and
require both supplied names to win their corresponding comparisons.

Separately ask if Key reaches 80% of the contemporary Dense count
on Late in each gap and seed. The prior F202 decision is unchanged.
Positive median influence and paired gains do not imply accurate
generation. Use of the open fixtures and observation of the F217
controls make this exploratory. No closed exam.

## Checks

Use the 3090. Pin each F202 verified reader, restore the F195
rows, reproduce every F217 input byte independently and check
the position vectors at the first and final names. Check Phase
against an independent forward adding the offset vectors at the
embedding. At each candidate letter in both gaps and initial classes,
a suffix edit on the pilots must leave prefix logits
unchanged while affecting later logits. Compare two independent
normalizations. Recover F202 medium scores on the native device
to 0.00001 bits, with no paired changes. On cross-device 1461,
allow up to 0.005 mean absolute bits per model and two different
paired decisions per model, as in F219. Stop on admission failure,
nonfinite scores, verification disagreement or a 12-minute stage.
Re-evaluate all scores from each frozen checkpoint for verification.
