# F317 · Can an edit survive a change of reader?

[F288](../00288-subword-edits/README.md) could change one noun
in a short message by adding a direction estimated from other
sentences. The recursive Mean reader lost Kate and failed the
intact-reader screen. [F296](../00296-subword-prevention/README.md)
recovered many natural occurrences of Kate. Also, the new readers
rarely decoded earlier F259 leaf messages. Perhaps the *difference*
between two messages travels better than either message alone.

## Freeze all weights

Use F288's 3090 and unchanged eight-subword reference and evaluation
sets. Use intact F288 archives for F259 Mean and F263 Mean with
same-device byte and choice replay. Recreate the F296 Uniform and
Freeze writers from their fixed checkpoints. Verify their first
256 report leaf packets against archived F296 choices following
F288's cross-card rule of at least 99% token agreement and 95%
accuracy. Require exact replay on the current card.

**Uniform** is primary. Freeze is a separate comparison. Rerun the
F288 direct, inverse, unrelated, other-position, swapped-slot,
analogy and opposite-analogy edits on each reader individually.
Also borrow the matching **F259 Mean** directions from before
recursive training. Apply them to a new sentence encoded by each
of Uniform, Freeze and F263 Mean. Test the correct pair and
position and the unrelated and inverse controls. Keep the
decoder fixed to the recipient. For comparison, send old intact
F259 messages to the same recipient. Measure intact source
reading at the ID and whole-sentence level. This comparison
receives the old packet alone. Borrowing receives a newly
encoded source and a shared edit. Keep these costs distinct.

Use all 64 reference differences per direction in FP64, two
ordered slots each 256 numbers wide. One direction costs 4,096
bytes. Keep the original scale without aligning writers.
Add the chosen difference, normalize each slot separately and
serialize as 1,024 bytes of FP16. No target, source text, other
activations or direction metadata reach the decoder. After
editing, compare messages against the 2,560 requested targets.
Show both whole-sentence and noun results. Count collateral
damage and give a breakdown by position and name. Check the
mean cosine between each reader's 40 local directions and the
40 corresponding old directions as a diagnostic.

## Decision

Score the same 2,560 evaluations and 2,560 reference rows with
the unmodified F288 eligibility and edit checks. At both positions
and on both sets require at least 90% intact sentences and 95%
intact nouns. Report direct edits, position transfer and analogies
separately. An ineligible reader gives an inconclusive primary
result while still allowing descriptive counts.

* The recipient's own direct edit must pass F288. At least 75%
  exact and at least a 25-point advantage over each of unchanged,
  inverse and unrelated controls with a positive paired 95% lower
  bound. The F259 sender must pass this too.
* Primary success requires the **borrowed** direct edit on Uniform
  to meet those same gates and have a paired 95% lower bound over
  the recipient's own direct edit above −5 points. A miss after
  both local controls work is a negative transfer result.
* Use F288's 5,000 paired crossed draws over five groups, eight
  evaluation names and eight endings. Do not select readers,
  edit magnitudes or examples from final results. This tests
  literal edits with known source noun and position. Even
  successful borrowing would leave general analogy open.

## Qualification

Bind F257, F259, F263, F288 and F296. Check eligibility, exact
panel, source erasure, known changes and damaged neighbors,
reference signs, fixed positions, output normalization,
donors and coverage before scoring. Keep all intervention
packets, predictions and metrics. Require same-card regeneration
and independent CPU checks on packet bytes, original panels,
choices, contrasts and decisions. Stop for changed input, failed
control, nonfinite output, disagreement or over 30 minutes per
command. The closed exam stays sealed.
