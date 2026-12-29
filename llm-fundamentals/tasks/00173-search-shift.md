# F185 · Does a little local context unlock distant association?

**29 December 2026** · [F184](../00184-search-bind/README.md)

In F184 both Dense readers used distant values without associating
them with the requested letter. Test one parameter-free change
at the input, before positional encoding. Add half of the embedding
one byte earlier, padded with zeros. For a digit in @A5 the added
vector represents A. A two-byte delay supplies the @ instead and
controls for extra signal, scale and cost. Apply the shift at
every position. Parameters, positional signal, tokenizer, attention,
training stream, batch size, objective, final-byte readout, F157
starting weights and update schedule are unchanged from F184.

Train both delays from both starts for 2400 updates each on one
4090. Reuse F184 deterministic training, warmup, optimizer, single
record measurements every 480 steps, validation and reporting.
Keep the original F184 no-shift result as baseline after verifying
its checkpoints and inputs. Do not tune on the already observed
passage. Include new counterfactual groups from seed 185004 at the
end to check transfer, no closed exam. Score assignment swaps,
question changes, right digit, decoy, both questions and all four.
Teacher labels are used only to score after the question.

Before training, require F184 setup, source, weights and data
identity, exact previous-byte arithmetic with zero boundaries,
unchanged prefixes under later edits, sensitivity to an earlier
edit, and agreement between three eager and captured updates with
changed batches and zero rate as in F184 for each start and delay.
Check new groups and suffix disjointness. Stop at failed admission,
nonfinite predictions or 15 minutes compute.

Each qualifying model must meet the F184 116/128 hits per band and
72/96 groups on both report and additional probe with zero groups
under local and erased controls. Credit adjacency specifically if
the one-byte delay qualifies and wins at least 20 percentage points
on complete groups against the two-byte delay on each probe for
both starts. Mark a split result inconclusive. Only qualifying
readers can enter sparse tests. Failing this control calls for
testing a single symbol per record before training a search.
