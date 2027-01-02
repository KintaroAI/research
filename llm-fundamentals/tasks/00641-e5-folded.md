# F653 · Does F651 need a short word list or a large readout?

Two independent checks against the same [F651](../00651-e5-identity/README.md)
aligned readout. **Open** lifts the choice restriction. **Small**
keeps it and reduces deployed weights. Do not give Small credit
for unrestricted selection even if both agree on these records.
One RTX 3090, 25 minutes, no parameter fitting, new prompts or
closed exam. Score separately. Retain failures and report the cost.

## Remove the 81-token choice restriction

Take the aligned float32 F651 vectors for the two names. Reproduce
them from the stored E5 and the fitted weights. Score all ordinary
Qwen input tokens with the [F647](../00647-e5-certify/README.md)
method. Group only byte-identical BF16 vectors, taking the lowest ID.
Perform both exhaustive float64 passes, check every choice and retain
exact close-call certification. Use no cast or position-specific
vocabulary. Preserve the six other tokens from F651. F647 already
checked the three variable nonactor positions against the full
ordinary input table. No inference-time restriction on Qwen answers.

## Reduce output matrix size at fixed vocabulary

Write the two actor weight matrices as W₁ and W₂. Let V have one
row per unit-length input embedding from the same 81-token bank.
For a feature vector z the name maximizing cosine with zW also
maximizes zWVᵀ when zW is nonzero. The omitted norm is constant
across candidate words for that position. Combine W with Vᵀ ahead
of time. Retain both 1,025 by 81 products in float32. Report
deployment size, arithmetic, FP64 reference, weight rounding and
margins. Keep exact IDs, no near-tie exemption. A failure here
does not affect the separate full-vocabulary test.

## Qualification and decision

* Require all F651 files and decisions, old schedules, aligned word
  choices and six-bank replay including 6,144 reader predictions,
  top two and fixed-order and unrelated controls. Verify all
  4,608 actor vectors and input alignment before interventions.
  Test the folded algebra, winner ordering and rounding controls
  on known cases. Require [F644](../00644-e5-canonical/README.md)
  probe reproduction including its two flagged choices. Verify known
  and unseen embedded words, address displacements and query logits.
* Write and hash both sets of 384 eight-token rows for Old and New
  with raw and eight-bit input, plus both raw mixed groups, before
  any reader outcomes. Check every score and unchanged position.
  Replay Qwen on all requests with both methods. An arm passes only
  if every input choice and every top two output ID and value equal
  F651. Recount exact answers, ordered names and panels separately,
  and changes clustered by the 24 original name pairs (20,000 draws,
  seed 653). Report even a single loss. Count materialization and
  recurrent work separately. No speed claim from dimensions.
* This checks the aligned pathway only. The training examples
  expose all 81 words. Even exact agreement cannot tell whether
  new names or unstructured text would survive. The small product
  cannot output continuous vectors, a full vocabulary, or serve as
  a substitute for the original weights in a later update.
