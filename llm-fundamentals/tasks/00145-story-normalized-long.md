# F157 · Native 8,192-byte training with normalized queries and keys

**29 December 2026.** Run the [F153 protocol](00141-story-long.md)
on the 3090 with one new reader configuration for both arms.
Use the [F156 normalization](00144-story-normalized.md) and the
original F149 0.0003 peak schedule, including its ramp, plateau and
cosine endpoint. This supersedes the F153 peak of 0.00012.
The untried plain F153 runs are deferred. [F149](../00149-story-rate/README.md)
showed that reducing the learning rate did not reliably stabilize the
models. At 20k the first F154 plain Dense fit scored 1.49 on validation
against normalized F151's 0.84 at its higher rate. F151 kept learning
on both models with higher compute cost. Measure whether the timing
advantage from F144 at a long context survives both normalization and
actual learning. This test can stand alone.

## Exact scope

Use F153 seeds 1461 and 1462 in the same reversed pair order, identical
8,192-byte rows, batch two, 100k updates, GPU, verdicts, metrics and
audits. Recheck all F153 setup criteria at native length. Additionally
use both primary normalized-reader checks from F156 at 8,192, including
direct FP64 attention and cached decoding. Verify the data, F149
schedule and F151 recommendation independently. Stop before learning
on any failure. Use the native 8,192-byte cache and all eight original
prompts per model and seed. Require healthy fits under the F153 rule.
A useful speed gain requires at least 1.25× the targets per second for
Cross on **both** starts and a gap of at most +0.05 bits per byte on
each at matched data and at the original matched-time decision. Report
loss and sample behavior even if there is no speed advantage.

The second start can run only if the first pair is healthy and the
observed wall cost of the first pair plus a 5% buffer fits before
11:40 UTC. This replaces the earlier buffer to allow a second pair
on the more expensive normalized reader. If only one pair fits,
make no two-start claim. The 20-minute end reserve covers the
independent audit, samples, archive and publication. The 1,638,400,000
targets per fit are identical to F149 and F156 with longer contexts
and a different shuffle. Most passages contain several independent
stories. Do not infer useful long-range dependencies from the scores
alone. Maintain the sealed examination.
