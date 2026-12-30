# F423 · Does a fused tree walk help at real sequence lengths?

[F415](../00415-recsa-pool/README.md)'s reference implementation
gathers individual vectors, taking about 27 seconds for a panel
Dense processes in 1.1. Can a fused kernel improve the practical
cost without changing the recursive selection rule?

## Inference only

Freeze F415's learned keys and F258 backbone. Use one program per
query and head, descend in chronological order through eight-way
groups, retaining eight including the current branch. Use the same
position convention and shared softmax. Accumulate as levels arrive
and do not allocate any token-by-token score matrix. Only change
the implementation. Floating point reduction order and deterministic
handling of tied branch scores can change individual choices.

Compare the reference, Fused and unmodified Dense with causal
FlashAttention at 1,024 inputs. Also compare Fused against Dense at
4,096, 8,192, 16,384 and 32,768. Extend the same rotary base,
using the first intact report sequences. Evaluate full prefill
through final hidden states using batch one, four layers, BF16
projections and FP32 residuals. Include tree construction, poolers
and rotations. Time the common vocabulary head separately on a
1,024-token tile. Report actual steps per second, peak incremental
allocation and score counts. Use CUDA events around eager calls,
warm each path five times and alternate order within each of
12 blocks of three calls. No concurrent job on that GPU for measured
comparisons. Use fresh-process repetition with another schedule
orientation. Separate short-prompt cost and potential crossover.

## Admission and decisions

Require real F415 and F258 weights and inputs. Test every level
against a direct tree walk in FP32, including a partial prefix
and mandatory current expansion. Check dense equivalence at lengths
up to 64. Feed planted evidence, break it, and edit the future.
Require max absolute single-head error below .0001 on non-tied
small random controls. Check every selected parent with stable
ties on identical keys. Verify correct expansion for each depth.
For real inputs separately compare a trace against a reference
that checks candidate scores. Require any discrepancy to be within
.0001 of the cutoff and to retain a valid complete prefix. Verify
that all lookups count beyond the warmup. Stop before timing if
the measurements or paths are invalid.

At 1,024 positions repeat all 512 name edits and 64 text rows.
Require total win count within five of F415 Learned, no more than
five changed paired decisions and language cost within .005 bits.
These are F415's small-effect thresholds. Report any distance bands
that change. Require a practical improvement of 2× over the gather
reference at 1,024 in both timing passes. A separate crossover
claim requires 1.10× over FlashAttention at 32,768 in both passes.
Use median block times. Report raw paired speed ratios. Report
timing disagreement as inconclusive. A failed functional check
rules out both claims. No quality or extrapolation claim above
the trained length. Recount paired scores and timings independently
on CPU. Stop on failed setup, verification or deadline.
