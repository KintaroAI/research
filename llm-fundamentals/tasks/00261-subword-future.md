# F273 · Does predicting ordinary text make related summaries easier to find?

[F265](../00265-subword-consequence/README.md) used a scripted future
that revealed who had what. Test its predictor with ordinary story
continuations. Hold the [F259](../00259-subword-slots/README.md)
Vector writer, detail and decoder fixed. Learn one search key per
eight-ID span. Neither a template nor a search label enters training.

## Two fits on the same messages

Use the three open [F257](../00257-subword-corpus/README.md) splits.
In each split, randomly permute disjoint blocks of 32 IDs. Take one
16-ID run per block at a uniform offset 0–16. Skip any run containing
a newline byte, including inside a piece, so no story separator can
occur. Use NumPy default generators with seeds 2731, 2732 and 2733 for
training, validation and report respectively. Take 4,194,304 training
pairs without reusing a location. Repeated text at different locations
is allowed. Take 1,024 validation and 8,192 report pairs, skipping
duplicate complete 16-ID runs within or across these lists and the
chosen training rows. Eight-ID fragments and words can recur.
The F146 split excluded canonical document duplicates. F268 separately
excluded training documents and exact eight-ID training hits for the
natural test. Reuse the verified F260, F267 and F269 archives unchanged.
These are open probes, not new independent exams. Keep the closed exam sealed.

Encode IDs 1–8 and 9–16 separately in batches of 256 on the 3090,
as in F259. Share the frozen FP16 payloads across fits. **Future**
targets the next pair of slots. **Shift** rotates the same 256 target
rows forward one position in each randomized batch. The target
multiset is identical on every update. Count coincidentally unchanged
targets. **Raw** keeps the original message without fitting.

Use F265's identical FP32 512→512→512 maps, standard biases, input
scale 16, GELU, no skip connection, per-slot L2 normalization and FP16
round trip. Initialize both with PyTorch seed 2731. Minimize squared
error with AdamW at 0.001, defaults otherwise, norm clip 1. Interleave
16,384 updates per map. Log validation at 0, 512, 2,048, 8,192 and
16,384. Only terminal weights count. Do not choose a checkpoint or
adjust a rate from these results.

## Did the predictor learn anything?

On the held-out report pairs, group consecutive draws by four. Each
current span must find its actual next message among those four by
negative FP64 MSE. Split votes tied within 1e−9. Each candidate is
correct once. Compare Future, Shift, copying the current message and
the training-target mean. Report unnormalized and per-slot normalized
constant MSE separately. The unnormalized mean has a scale advantage
over the unit-constrained map. Report the subset where adjacent spans
share no ID as a diagnostic. Repeated phrases, syntax and punctuation
can help this task.

Require Future's lower 95% bound above 25%, a positive paired lower
bound over Shift, and a positive lower bound on MSE saved relative
to the **normalized** constant. Use 5,000 bootstrap draws of whole
four-way groups, seed 2731. Intervals describe these sampled groups.
Several groups can draw from the same story. Report distinct keys,
largest share, centered variance and covariance participation ratio.
A tiny spread can be amplified by centering even with unique keys.

## Does it transfer?

At lookup each map sees just the current completed message. Compare
two independently predicted keys by centered cosine. Center each map
on its own 2,048 transformed F259 calibration spans. Open the winning
address through the **original** detail. A stored key costs another
1,024 bytes unless recomputed. No observed successor or decoded word
can enter a ranking.

Use [F269](../00269-subword-natural/README.md) intact natural word
families as primary. Reuse both directions, the same fractional
votes, decoded and joint gains over uniform, and the 5,000 paired
orientation-stratified resamples of the 64 episodes. Require the
original margins (≥40%, lower bound >25%, both directions >25%,
joint decoded gain lower bound >0) and positive paired lower bounds
for top choice over **both** Raw and Shift. Report the overlapping
40-episode subset, pooled search, fixed-context alternatives and
neutral-marker controls as sensitivity checks. Keep isolated target
and contextual controls separate. Report paired differences to them
before attributing an advantage beyond existing writer features.

Also reuse [F267](../00267-subword-animals/README.md) animal, action,
joint and theme choices and [F260](../00260-subword-events/README.md)
same and opposite role orders with their original resampling units.
These descriptive checks cannot rescue a missed primary endpoint.
Call success only when temporal skill and natural transfer both pass.
A temporal miss is negative for this forecast recipe and leaves the
transfer mechanism inconclusive. A skilled predictor with no search
gain is evidence against this recipe on these particular word pairs.

Before fitting, check sampling, frozen bytes and original probe scores,
an oracle, ties and wrong successors, shuffled correspondence, zero
and positive updates and source-only predictions. Require unaltered
frozen state, finite logs, exact key and decoder replay after reload,
matching scores and an independent CPU recount of the primary and
temporal decisions. Stop on disagreement or a command over 25 minutes.
