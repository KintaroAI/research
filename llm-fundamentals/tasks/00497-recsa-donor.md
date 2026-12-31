# F509 · Can unrelated history explain the gain from older summaries?

The preliminary [F506](../00506-recsa-aging/README.md) Age4
configuration saved .00411 bits over Local4 at 16K. At 65K the
direction reversed by .00061. Supplying any old words might improve
the calibration of the frozen model. Is the model using the specific
past of its own input? Test the original F506 first pass without
changing weights. An alternative explanation is that adding older
slots changes the softmax or supplies generic text statistics.

## Intervene on the summary bank

Keep F506's one-block and four-block exact bands. At each width
compare Local, Age and Donor. Local ignores older groups. Age uses
their usual keys and values. Donor uses all the original local-band
operations on its own stream. At each layer replace only the key
and value means sent from the older tree with those calculated by
an independent Age reader on the corresponding other history.
Generate each donor bank using that other sequence's own intact
prefixes at all four layers. Do not let anything from the recipient
alter the donor. Keep the same group ages, support, rotations,
multiplicity of eight per summary, softmax, and precision. Because
the intervention affects subsequent hidden states, deeper local
projections can also respond to the change. No raw source tokens
enter a recipient from its donor. Report this extra computation
as a diagnostic expense. There is no training.

## Rows and decisions

Split the 28 F492 report blocks into their four contiguous 16K
windows, keeping the next ID for scoring. The last window of each
was used in F506. Use the **other three** per block as the primary
contrast. Keep every fourth window as a separate replication of
the original endpoints. Score each window's final 512 next IDs.
This is reused open text. The first three sets of targets were
outside the F506 16K test. Each donor is exactly 14 outer blocks
away, swapped symmetrically. No length changes inside a comparison.

Test each width independently with width four primary. Use the
same paired 5,000 percentile bootstrap draws, seed 5091. Resample
14 independent pairs of outer blocks as clusters, keeping both
directions and all three windows together. Require a saving of
.002 or more bits per subword with a positive lower bound against
both Local and Donor on the primary targets to call this useful
content. Separately test equivalence of Age and Donor by requiring
the whole paired 95% interval strictly within ±.002. A point miss
is negative and an uncertainty-only miss inconclusive. Also report
first-choice changes and accuracies, absolute changes, largest harms
and original endpoint intervals. No claim about retrieving named
facts. A successful gain could depend on local document boundaries
or properties of the stream.

## Guards

Check original F506 16K losses and choices at all 28 endpoints for
each width and each Local and Age. Require self-supplied summaries
to reproduce the actual outputs at every layer, donor isolation,
correct temporal alignment and no influence from any hidden
suffix including the donor's. Stop on mismatch or nonfinite costs.
Recreate forecasts in reverse pair order. Check assignments,
answer identities, donor symmetry, control hashes, both panels,
all intervals and decisions independently on CPU.
