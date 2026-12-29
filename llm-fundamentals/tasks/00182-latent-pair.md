# F194 · Can a replacement pairing support both word edits?

**29 December 2026** · [F191](../00191-latent-recipient/README.md) · [Hypothesis](../../LEARNED_SUMMARIES.md)

Keep F190 Ordered, F157 Dense 1461 and F191 Ordered completely
frozen. Test arithmetic on FP32 messages to separate reuse from
quantization. Fix the last eight bytes in 128-byte inputs to an
adjective, a space, a noun and a period. The first 120 bytes
are arbitrary TinyStories context. Use 1,024 blocks per split.

## Estimation and held pairings

On train rows 256–271 in 8192-byte units, compute a mean paired
message difference from new to red across car, box, hat and bed.
Use one noun per context in cyclic order. Separately estimate
cat to dog across wet, sad, fat and old. Do not use the target
combinations to choose either vector or its scale. No tuning.

On validation rows 2–17 check exact direct decoding of all four
phrases and isolation. Stop unless every phrase reaches at least
75% exact. Check shuffled coordinates preserve norms. Stop on
invalid data, nonfinite results or four minutes compute. Use
the 4090. No closed exam.

On open report rows 352–367, cross new/red and cat/dog. Start
from each of the four source phrases. Add or subtract each of
the two fixed differences, then both at once. Request the exact
changed phrase. Check the intended word, the unchanged word
and both words with punctuation. Include every case even if
the original reading was wrong. Compare with direct transmission
of the target, no edit, and the same signed changes under a fixed
random coordinate permutation shared between both directions.
Require 75% exact pooled for each single edit, 60% together,
40 points above both controls on the combined edit, 90% unchanged
word preservation for each single edit and 75% direct on every
report phrase. If the direct gate fails call it inconclusive.
Otherwise any failed criterion is negative.

This probes two supervised contrasts on four fixed strings. Only
the edit estimator holds out the word pairings. The codec and source
may know them. A positive cannot by itself distinguish reusable
spelling and position from meaning, or establish a language.

[F193](../00193-latent-edits/README.md) stopped before any edits.
Only change the first adjective from big to new. Keep the same
contexts and validation gate. Choosing a replacement on the basis
of a previous failed control limits the scope of a positive.
