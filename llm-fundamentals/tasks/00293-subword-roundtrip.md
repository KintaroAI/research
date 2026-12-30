# F305 · Does opening a story and saving it again preserve the details?

**Frozen readout only.** [F263](../00263-subword-recursion/README.md)
Mean recovered 98.28% of subwords on its first opening and 1,023 of
2,048 complete passages. [F280](../00280-subword-trits/README.md)
Hybrid recovered 85.45% and six complete passages. A copy that stops
changing can still be wrong. Test how much of the original survives
16 successive generations of saving and reading. Keep the closed
exam sealed.

## One root at a time

Start with all 2,048 F263 open report rows of 64 subword IDs, at
offsets 768 times the row index from zero in F257. Retain the exact
order. Run these frozen endpoints independently on the 4090.

| Label | Reader and writer | Persisted root | First-pass reference |
|---|---|---:|---|
| Mean, primary | F263 Mean | 1,024 B | Mean.npz · wire3 and pred[3,0] |
| Preserve | [F289](../00289-subword-preserve/README.md) Both, live tree only | 1,024 B | Both-report.npz · new and nn |
| Hybrid | F280 Hybrid, compact root and FP16 children | 96 B | Hybrid.npz · wire and pred |
| Uniform | [F296](../00296-subword-prevention/README.md) Uniform | 1,024 B | Uniform.npz · wire3 and pred[3,0] |
| Edges, when available | [F298](../00298-subword-edges/README.md) Both, compact at every boundary | 96 B | Both.npz · write3 and choice3 |

Require the first four verified archives. Include Edges if its verified
record is present at preflight. Lock that choice for replay. Record
absence explicitly. A present but invalid record blocks the comparison.
Use terminal weights even if a previous screen was negative and flag
any early stop. These comparisons involve different objectives and
training budgets. Preserve's projection and old packets are unused.
A lossless fixed-width baseline packs the original 64 IDs into 112
bytes at 14 bits per ID. Exclude shared weights, working space and
diagnostic traces from per-record storage.

For each row start at the source IDs x[0]. For each t from 1 to 16
write and then open one **new** root.

    packet[t] = serialize(frozen_writer(x[t−1]))
    x[t] = argmax_over_text_ids(frozen_reader(packet[t]))

The reader receives only the actual serialized root and fixed depth.
Discard writer activations and all descendants before opening.
The next writer receives only the preceding 64 greedy IDs. Do not
decode to Unicode and tokenize again. No source resets, correction
bits, token filtering, retuning, teacher forcing, sampling or early
exit on apparent convergence. Keep all steps, including the first
source, for evaluation only. Use the original 32-row BF16 Flash calls,
FP16 edge rounding and exact byte paths. Apply the Hybrid quantizer
just once per specified edge. Use F298's physical edge implementation
for Edges. Emit the first maximum under ties. Stop on nonfinite values
or invalid packets.

## What survives?

Report passes **1, 2, 4, 8 and 16**. Use the original source for
fidelity and the immediately preceding pass for stability.

* Give token, intact eight-ID leaf and exact 64-ID row accuracy, per
  position and by row. For every transition count right-to-right,
  new errors, repairs, repeat errors with the same wrong ID and
  switches between two wrong IDs. These partition 131,072 positions.
  Record all-pass intact, changed but currently restored, and currently
  wrong. Among the last group distinguish positions whose original ID
  has vanished from that row entirely from those where a copy of that
  ID remains elsewhere. This is an operational measure of erasure.
  Fixed-length substitution alone cannot establish deletion.
* Measure **additional damage** as the number of positions correct
  at pass 1 that were wrong at least once in passes 2 through t,
  divided by all 131,072 positions. Count each once, even if later
  restored. Also report endpoint loss among first-pass hits, recoveries
  among initial misses, net accuracy change and first-error histogram.
  A net score can hide errors and repairs that offset each other.
* Define strata from source IDs only. Use F257 training-count bands
  0, 1–99, 100–999, 1,000–9,999 and at least 10,000. Give pooled
  rare (under 1,000) and common (at least 10,000), both occurrence
  accuracy and equal weight per represented ID. Count names with
  the exact space-prefixed single-ID union of the 16 F292 names
  and 16 F285 actors, 24 distinct markers. For names, rare and
  common separately include immediate neighbors excluding the focal
  group itself, clipped to the row. Neighbor sets can overlap.
  Report position and row counts and null rates for empty sets.
  These markers cover only a subset of names and can include other
  uses of a word. Show additional damage by stratum.
* Compare each whole 64-ID trajectory by exact ID bytes. Starting
  with x[0], find the earliest step j at which a previous state i
  reappears. Record transient length i and period j−i. Separate
  correct fixed points, incorrect fixed points, longer cycles and
  unresolved rows. Show the period distribution and how many wrong
  fixed points appear among rows already wrong at pass 1. An exact
  first pass stays correct in a deterministic map. A later return to
  a changed original lies on a cycle. Sixteen passes cannot rule out
  longer transients or periods.
* Give distinct whole outputs, distinct leaves and distinct root
  packets with largest shares. Show the number of distinct ID types,
  lost and new types relative to the source, empirical unigram
  entropy and the five most frequent replacement IDs. Count
  previously distinct source rows now sharing an output. Distinguish
  many different wrong fixed points from unrelated inputs mapping to
  one common output. A unique long row can still lose important words.

## Is the same event still stated?

Run a **separate 768-row check** using complete 64-ID handoff
passages from [F285](../00285-subword-handoff/README.md). A pair
differs only by reversing the names in one sentence. Use the
existing passage IDs and actual locations. To omit duplicate query
variants take only query grammar zero. For each zero-based noun
row h, actor pair n, passage grammar g and object bit b keep location

    k = (h + n + 2g + b) mod 4.

Take both transfer directions at that location, labels b and b+2
in F285's original passage permutation. Order by h, n, g, b, then
direction. This gives 384 reversal pairs with 192 passages at
each location. Verify two swapped name slots and equality elsewhere.
The same recurrent procedure sees only the text. The scorer alone
knows the true event location. Leave this panel out of all natural
text denominators and decisions.

At each checkpoint apply the F285 parser to the 16-ID event slice.
Count exact giver, receiver and object together, valid but wrong
events, invalid events, role reversals with the right object, and
ordered roles ignoring a broken noun. Report pairs with **both**
transfers intact, plus pairs whose two initially different passages
now decode to identical rows. Once such rows coincide their future
cannot depend on the original roles. Report how many initially
intact triples and intact pairs survive every subsequent pass.
If fewer than 20 are initially intact, mark that conditional rate
descriptive only. Always report unfiltered counts. This tests
literal event retention in a narrow grammar. It does not establish
general semantic equivalence. Include the first fixed wrong row,
first nontrivial cycle and first lost event in source order when
present, with the original and subsequent text.

## Decision

Mean is the prespecified primary reference. Its repeated-use screen
requires all of the following.

* At most **one percentage point** additional damage through pass 16,
  with the 95% upper bound at most one point. This adapts F296's
  natural token margin to the stricter cumulative measure.
* At least **95% token fidelity** at pass 16, as in F289, and a lead
  of at least 30 points over a half-panel donor at that step. Use
  the 1,024-row rotation of pass-16 outputs, checked by opening
  rotated root packets. Require no root or full text with a share
  above 5% at a reported pass, following F298's packet screen.

A failed point condition is negative. If all point conditions pass
and uncertainty alone misses, call the result inconclusive. Apply
the same tests to the other arms as diagnostics and give the drift
criterion separately. An already weak initial reader can stabilize
without becoming accurate. Never promote a secondary arm into the
primary decision.

Use F270's 5,000 paired draws of 2,048 whole rows with replacement
and seed 2701. Take percentile 95% bounds for additional damage,
pass-16 minus pass-1 accuracy, and differences versus Mean in
pass-16 accuracy and additional damage. Also compare Edges with Hybrid
when available. A benefit requires the paired interval to exclude
zero in the favorable direction. These describe this open panel and
one checkpoint per policy.

## Setup, controls and budget

Check verified study, setup, code, model and archive hashes. Rebuild
all report rows and frequency masks without inspecting predictions.
Require all 24 name IDs distinct and at least 20 focal positions
across ten rows each for pooled names, rare and common. At pass 1
reproduce **every archived report packet and greedy prediction**
for every included policy. Reproduce F285 Mean on the selected
passages too. Check physical packet size, actor reversals and donor
response after erasing the source. Test the Hybrid byte codec
against F280's independent implementation. Confirm the fixed 14-bit
baseline round-trips the full report including ID boundaries.

Exercise the scorer with planted identity, constant collapse,
separate wrong fixed points, period-two cycles, a delayed repeat,
loss followed by repair, a wrong-to-wrong switch, and an erased ID
versus a surviving copy elsewhere. Require the event parser to
recognize every clean event, actor reversal, noun loss and malformed
verb. Check thresholds and zero denominators. For every matching
input row across steps require matching packets. For every matching
packet require matching outputs. No merged trajectories may split.
Keep the complete uint16 text history and all uint8 roots. Require
fresh-process replay of all bytes and choices and an independent
CPU recount of transitions, recurrences, strata, event checks,
paired intervals and verdict.

A full sweep of five readers takes 225,280 row passes or 7,040
batches of 32, before controls. Target under ten minutes per sweep
on the 4090 and record wall time separately from replay. Cap each
command at 30 minutes to allow for a shared card. Stop on failed admission, changed inputs,
replay disagreement or timeout. A blocked comparison remains
unscored. No training or closed-exam access.
