# F494 · Can a second reader use the search skill on other stories?

[F489](../00489-recsa-relay/README.md) passed its 4K tests but
missed at 16K. Freeze the 4K method. Test whether the gain
generalizes within TinyStories, and price its effect on ordinary
text. This is a test of **answering one query at a time**. Earlier
positions in the recipient stay in their ordinary state. Computing
the altered state from scratch on every step is expensive.

## Different edited prompts

Take all 384 F452 open pairs outside F489. Keep their F452
breaks and 3,072 inserted words, either before or inside the
story. Preserve both edits separately. Use the F461 Address
head to select one earlier location from the 64 visited leaves
and request that group in each head of the F420 recipient.
Neither gets an answer or the location of the edit. Match F489
controls with Free (ordinary score selection), Displaced (F461
Offset) and Nearby (flip bit five of the address unless future).
Score the sender alone and record correct proposals and
first-choice accuracy as additional diagnostics. All sender
rankings and requests are computed independently for each edit.
Retain per-query work counts, leaf scores and selected addresses.

Use the original F489 thresholds multiplied by three. At least
96 correct groups on both interrupted edits, 75 interrupted
paired wins and 30 additional paired wins over **each** control
with a positive paired lower bound. Keep at least 90% of intact
Free pairs by count. Test the combined advantage over the
sender separately, requiring a positive lower bound. A pair
win requires both correct preferences among the same two
possible names. Distinguish a token winning first place in the
whole vocabulary. The edits and interruptions are previously
analyzed open data, separate from the F489 sample.

## Ordinary effect

Use all 120 of F459's open report windows, sliced to their
final 4,097 IDs. Measure the last 32 consecutive next-token
forecasts, 3,840 targets in total. This gives positions 4,064
to 4,095 inclusive. Keep the route calculation and single-site
intervention identical. Compare Free, Relay and Nearby on
the same histories. The actual next word is hidden. Calculate
the change in bits per word against Free overall and on F441's
404 name-like IDs. Require at least 100 such targets.
Use the practical margins of F465 as the safety test. Require
an upper bound below .002 extra bits overall and .05 on the
eligible targets. Report harm by target, worst losses, and
changed first predictions. Costs include the whole softmax.
Report deployment costs as two independent reader passes plus
rescoring, even when a control can share an intermediate result
in this offline experiment. This is a different text length and
reader from F465, so compare to this experiment's own Free.

Require both recall transfer and safety for the joint claim.
A point miss is negative, a miss on uncertainty alone is
inconclusive. Use paired bootstrap over 384 story identities,
retaining both edits and placements, or over 120 full windows
for ordinary forecasts. Use 5,000 draws with seed 4941.
Compute the eligible cost from the total sum divided by the
eligible count in each draw.

## Checks

Stop before comparison unless both 4K placements match F489
on a fixed first eight stories, including leaf scores, requests
and forecasts. Require the F452 construction and F441 label
table, and distinct identities from F489. Check unchanged
results on replacement of hidden words, equal recipient work,
complete causal coverage, scoring and decision boundaries.
Stop on nonfinite scores, wrong group access or altered
archived inputs. Recreate every output in a fresh process
and independently audit addresses, comparisons, paired counts
and costs on CPU. No fitting or closed data.
