# F151 · Can bounding attention scores prevent high-rate failure?

**29 December 2026.** [F148](../00148-rate-check/README.md) found
a collapse with and without graph replay at a peak rate of 0.0015.
[F146's stability note](../00146-story-depth/stability.md) suggests
a direct intervention. [Wortsman et al.](https://arxiv.org/abs/2309.14322)
link high learning rates to attention logit growth in small models.
[Zhai et al.](https://proceedings.mlr.press/v202/zhai23a.html)
track attention entropy during instability. [Henry et al.](https://aclanthology.org/2020.findings-emnlp.379/)
use normalized directions with a learned scale. Here use a fixed
scale to make the score bound explicit.

## One change

For each 64-component query and key vector x in every head of every
layer compute x / sqrt(mean(x²) + 0.000001). Use FP32 and cast back
to the projection dtype before attention, including before forming
remote means. Leave values unchanged. No learned gain or extra
parameters. Keep the default 1/8 scale on query-key dot products.
In exact arithmetic each vector has norm at most eight. An average
of bounded keys has the same bound, so absolute attention scores
are at most eight. Rounding can change the observed maximum. The
extra work is linear in sequence length at fixed width.

Use Dense and Cross, each with and without this normalization.
Start at seed 1461. Reuse the **verified F148 graph-high** arm as
the plain Dense control. Check every checkpoint against its original
hash and rescore the validation and final report losses on the same
3090. This is a historical comparison sharing the same bytes, reader,
optimizer, schedule and hardware. There is no fresh replication of
that control. Train plain Cross, normalized Dense and normalized Cross
in that order. Confirm identical weights before the intervention
within each architecture. Use F146's read-only TinyStories cache
and first 20,000 updates of its permutation of 800,000 rows.
Each fit gets 327,680,000 target bytes in 8 × 2,048 updates. Use
F144's CUDA graph step, BF16 Flash attention with FP32 weights,
AdamW betas 0.9 and 0.95, decay 0.05, gradient clipping at one,
1,000 steps of linear warmup to 0.0015 then hold. Score before
updating. No access to the closed exam.

## Preflight

The cheapest misleading outcome is normalizing the wrong dimension
or changing the value path. Before training check the [admission
rules](00139-qk-scale.json) on the actual inputs and exact code.

1. Match F146 cache, model sources, draws and initial weights. Check
   every input and target shift on the training prefix and validation.
   On all 524,288 validation targets recover the oracle, reject
   rotated byte logits and read uniform loss within 0.00001 of eight.
   Require the archived plain Dense failure of at least half a bit
   and rescore F148 checkpoints within 1e-9. Match its measured 3090
   software environment.
2. For all four readers compare one real 2,048-byte validation window
   in FP64 with F143's explicit block and softmax reference, adapting
   it to normalize separately via vector lengths. Check all token
   logits within 1e-8 absolute and every layer's Q, K and V projection
   gradients against that reference within 1e-7 relative L2, including
   a nonzero gradient on all three paths. Compare a plain and normalized
   forward for each architecture and require at least one changed logit.
3. On an actual training batch through each normalized reader, check
   every layer's BF16 query and key vectors against independent FP64
   normalization rounded to BF16, require unchanged values and check
   score bounds via vector norms, including actual remote means in Cross.
   Allow 8.2 after rounding. Amplify raw queries and keys 100-fold
   and require an unnormalized score above eight and a bounded
   normalized score. On all four readers check three future edits
   including a block boundary, correct graph rates and inputs and
   relative difference within 2% of eager displacement after eight
   updates. Stop on nonfinite pilot values or a missed prerequisite.

## Decisions

Use F148's checks at 0, 500, 1,200, 3,000, 6,000, 7,700, 10,000,
12,000, 15,400 and 20,000 on 256 validation rows. Score all 4,096
report rows at 20,000. Save each checkpoint and independently rescore.
Measure first-layer saturation with the [F146 diagnostic](../dev/story_attention.py)
in FP64 on the first eight validation rows. At each block end,
count all 512 head distributions assigning over 0.999 to one key,
including empty slots. Record mean entropy, query and key RMS,
and gradient norm before clipping. Check the attended vectors
against explicit attention at every measurement.

* Use F148's definitions. Collapse means a rise of at least 0.50 bits
  from a previous sampled validation best at or below 1.5, or a
  nonfinite update after that milestone. Usable fits finish at
  most 1.5 on both sets with no validation setback above 0.10 from
  step 6,000 onward. Stop a nonfinite fit and keep its trace.
* Call a rescue per architecture if the plain fit collapses, the
  normalized fit is usable and its last validation loss is within
  +0.05 of the plain fit's best, using F146's margin. If the plain
  fit stays usable assess preservation by the same +0.05 limit
  on final report loss. Leave rescue open for a stable baseline,
  or both claims open if the plain fit satisfies neither rule.
* Recommend a longer trial only if Dense is rescued, Cross passes
  its applicable test and each normalized fit keeps saturation at
  or below 5 of 512 (under 1%) at every check from 6,000 onward.
  Report other outcomes separately. Neither a bound nor low
  saturation alone establishes learning. One seed cannot establish
  the rate of instability across starts.
* Time all four readers afresh. Use F144's three shuffled rounds
  with eight warmup updates and five synchronized 16-update samples
  per round on the first 88 actual batches. Include data gathering,
  device rates, backward, clipping and updates. Exclude graph setup
  and evaluation. Report median milliseconds, peak allocated memory
  and paired round ratios. Discard all timed weights. Measure elapsed
  training separately for the three new fits in synchronized groups
  of 100. F148 lacks those timings, so use the new short benchmark
  for direct comparisons. Make no equal-time quality claim.

Limit to one 3090, one seed and 75 minutes including checks. Preserve
failed controls and incomplete arms. Requalify after changing inputs,
model, optimizer, device or scoring.
