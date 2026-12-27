# 00060 · Can the predictor learn when to trust recent errors?

**2026-12-27** · [F00073](../00073-switching-clocks/README.md)

[F00070](../00070-identical-endings/README.md) benefited from previous
forecast errors on 256-character visits. With 32 characters per visit,
the same filter lost to equal weights. Test a small online mixture of
switching rates on the same two frozen 20,000-model snapshots. The
predictor receives no durations, labels, transition signals or resets.

## One adaptive rule

Keep both F00062 forecasts, original dispatch, normalization and all
eight input characters from the actual stream. Reuse three possible
rates for the probability of switching between the earlier and later
snapshots after observing one answer.

* **Slow** uses 1/256, the F00070 filter.
* **Fast** uses 1/32.
* **Equal** uses 1/2, erasing the preference on every step.

Each starts neutral, forecasts a mixture of the same two distributions
and updates only after seeing the answer, exactly as in F00070.
**Adaptive** starts with equal weight on the three rates. Its forecast
is the weighted average of their distributions. After the answer, multiply
each rate's weight by the probability it assigned to that answer.
Normalize, then replace 1/1024 of the weight vector with the uniform
prior. This allows a previously disfavored rate to recover. Carry all
states across every switch. Include the constant equal average of the
three rate forecasts as a control for mixing without adaptation.
This still uses two neural evaluations per target. No tuning, training
or source-specific initialization.

## Fixed and mixed visits

Use F00070's first 65,536 characters per open probe in their original
order. Burn only the initial eight characters of the entire stream.
Start once with Shakespeare and once with GPT-4 TinyStories for each
schedule. Verify the original 256 and 32 schedules, both snapshot losses
and Slow and Equal against F00070. These are known development cases.

For the mixed test, create four consecutive stretches, each 16,384
characters per source. Alternate stretches centered at 256 and 32
characters per visit. Run both long-first and short-first and both
source starts, four streams total. Within each stretch, alternate sources
as before. For mean m, each source contributes exactly 16,384/m visits.
Independently per source and stretch, draw half that many integer offsets
uniformly from 1 through m/2. Use both m minus and m plus each offset
then shuffle all lengths. Use NumPy default_rng with seed 2773 plus twice
the zero-based stretch index plus the source index (S=0, G=1). Preserve
all text and physical seams. The two source starts reuse the same draws.
No schedule or random seed enters the predictor.

## Decision before results

Use bits per character, lower is better. On each stream identify the
lowest whole-stream loss among Slow, Fast and Equal after scoring, only
as a reference. To call adaptation useful require all of the following.

* On every mixed stream save at least 0.005 against this best fixed rate,
  with at most 0.01 added on either source versus that same rate.
* On every fixed stream stay within 0.005 of the best fixed rate.
* To call the short-visit failure repaired, separately require a saving
  of at least 0.005 over Equal on both fixed 32 streams.

Report each decision independently. Compare with the constant three-way
average. Identify whether faster switching helps immediately after each
change or later. Show the first eight targets separately from later
ones, weights by stretch and losses on F00070's exact matched conflicts
using the same training-only definition and equal history weighting.
As a diagnostic only, compare to hindsight selection of a single best
rate for each stretch without resetting its evidence.

Stop on nonfinite values, mismatched F00070 references, failure of
normalization or causality. Check that changing the current and later
targets leaves the current prediction fixed. Independently verify the
recursion and the bound on excess loss from tracking the best fixed
rate. Run all conditions even if one quality criterion fails. CPU only,
at most three threads. Repeat, archive, document and provide an offline
viewer. The same open texts under several schedules cannot establish
generalization to new sources.
