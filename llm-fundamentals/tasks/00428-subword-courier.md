# F440 · Can a learned message beat the language embedding mean?

[F418](../00418-subword-bridge/README.md) and
[F424](../00424-subword-anchor/README.md) found that simple
pooling easily beat tree summaries on continuation. The last
literal and the table used for the earlier mean mattered.
[F428](../00428-subword-peer/README.md) found that an independent
reader could use a foreign mean after fitting an interface.
[F434](../00434-subword-lexmap/README.md) found that a short
dictionary still left a large penalty on unchanged interfaces.

Test whether a predictive and reconstructive writer trained with
one language model transfers to a second through a freshly
learned interface. Give the earlier 15 subwords one FP16 vector
of width 256. Supply subword 16 as one literal ID. Count bytes
and positions separately. No cached hidden states reach the
listener. The language models share training text and tokenizer.

## Two phases

Freeze A from F258 and B from F428. The writer in phase one
sees only subwords 1–15 embedded by A. Start with a simple
mean. Add a learned position-specific linear projection of each
embedding before averaging, and a learned projection of the last
state of two trainable causal blocks copied from A. Start both
residual paths near zero. Normalize each vector to the RMS scale
of A's mean on the first 4,096 writer examples. Round to FP16
before transmitting. Use F418's 512-wide two-layer adapter on
that vector and A's embedding of the last literal. The two soft
positions feed frozen reader A. Use mean cross-entropy on the
next eight subwords, revealing true IDs after each forecast.

* **Joint** also reconstructs the ordered first 15 IDs in
  parallel from the summary alone, without the literal, other
  true source IDs, or the language model context. Use a two-layer
  network with hidden width 512 and one 256-wide output per
  position. Normalize each output and score with A's frozen
  word table. Add 0.25 times mean reconstruction cross-entropy
  to the forecast loss.
* **Predict** starts identically and omits the auxiliary loss.
  Fit it on exactly the same writer windows. Only the writer
  survives for phase two. Keep the phase one heads for
  diagnostics.

Freeze each writer before phase two. Use B with **new** adapters
trained on a separate part of the stream. No gradients or
targets from this step reach either writer. Fit identical fresh
adapters to Joint, Predict and three controls. **MeanA** uses
A's mean of the 15, **MeanB** uses B's, and **Recent** averages
B's embeddings with exponential weights of half-life four IDs.
Match each method's RMS on 4,096 listener training examples to
MeanB before storing the wire. Every method uses B's embedding
of the same final ID. Every listener also learns a separate
reconstruction head as above with B's frozen output table.
That head receives only the first slot and shares no parameters
with the forecasting adapter. Use separate gradient clipping
for these independent heads, or fit independently.

## Data and update budget

Draw 24-ID windows of F257 training text, starting every eight
subwords. For the writer use the first 210 million IDs. For the
listener start at 212 million. Skip windows containing a newline.
Keep the two training regions disjoint. Neighboring examples
within one region may overlap. Exclude any training row with
a first 16-ID source matching an evaluation or pilot source.
A stronger prefix exclusion is allowed. Use seeded permutations
without replacement of the remaining offsets. Do not claim
independent pretraining data.

In listener training exclude every window containing any of
476 subword types. Take the first 476 of the PCG64 seed 4401
permutation of ascending IDs with 3,000 to 30,000 occurrences
inclusive in the training text. They remain candidates in
the frozen vocabulary and may have been seen in writer training.
Measure continuation when any of the pooled 15 are held types
and reconstruction at their actual positions. This tests
out-of-calibration words, not new vocabulary.

Use batch 256, 32,768 steps per writer and 16,384 per listener
arm. Reuse F258's AdamW, clipping, precision and cosine schedule
with 512 warmup steps to .0005 then decay to .00005. One
initialization, no checkpoint selection. Inspect the 512 F418
pilot stories after 4,096 and at terminal steps. Save terminal
checkpoints and loss logs. Keep the closed exam sealed.

## Natural continuation and controls

Use the exact F418 pilot and two separate open report panels.
Use F418's 8,192 stories and the 4,096 F430 windows at columns
48 through 87, zero-based. The latter offset is new to this
comparison. These are reused open texts. Each row provides
16 context IDs then 24 targets. The first eight new targets
are primary. Score an additional eight after 16 visible IDs.
Count strict stories where no immediate target appears in the
16 source IDs. Exchange messages within groups sharing their
last two source IDs as in F418. Also score those exchanged
targets absent from both sources. Test whether reversing just
the first 13 subwords, keeping the most recent three identical,
changes forecast cost. Measure ordered reconstruction accuracy
per ID, per position and on whole sources.

For each panel separately, Joint must save at least .02 bits
per immediate target over each mean, Recent and its own
matched-ending exchange. Require positive savings against
MeanB on the strict stories and against exchange on targets
absent from both sources. Its listener reconstruction accuracy
must beat both means by at least two percentage points. Require
all paired lower 95% bounds above zero. Call a missed point
negative and a bounds-only miss inconclusive. Margins use the
F428 forecast rule and two additional ordered words per hundred.
Apply the same rules to Predict descriptively. Compare Joint
with Predict for the cost or benefit of reconstruction. Report
held words, reversal, delayed and syntax results independently.
Use paired PCG64 bootstrap intervals over 5,000 draws of stories,
or whole ending groups for exchanges.

## Blocked syntax setup and repair

The original plan at `98fab68d` had an intervening noun.
The last phrases of the example pair were “The boy near the
trees” and “The girls near the trees”. On 2,048 pairs the
full-context B reader scored only 21.92% both right. Single
preferences were 99.51% correct when the last noun agreed with
the subject and 22.41% when the two disagreed. This failed
the 40% pair floor and stopped the first setup before training
or admission. Keep that task blocked. Preserve its code,
inputs and qualification log under `blocked/`.

Replace only that control. Remove the intervening noun. Keep
the same pair floor and run all setup checks again. No change
to natural text, training or decisions. If this control also
fails, block the syntax claim and stop before training under
this plan.

## Same words, different subject

Build 256 distinct random frames. Each frame includes two
different subject nouns, one singular and the other plural.
The first sentence introduces both nouns. The next sentence
mentions one. The final phrase mentions the other followed by
a neutral three-ID relative clause. For example, compare

    The boy saw the girls outside. The girls ran. The boy who came back
    The boy saw the girls outside. The boy ran. The girls who came back

Score **was** versus **were** next. Require both correct strict
preferences to count a successful pair. Both variants contain
exactly the same bag and the last three IDs match. Within each
frame cross the assignment of number to the two subject nouns,
their order in the first sentence and the clause, “who came
back” or “who ran away”. Keep all eight pairs per frame,
2,048 pairs total. Require exactly balanced answer counts
for every last-three-ID sequence. A fixed bag or last three
IDs cannot answer both variants. Use canonical order for
computing the two unweighted syntax means to avoid rounding
leaks. Score each clause separately. Resample whole frames
for intervals. The nearest noun now determines the answer.
This tests order and short dependency tracking, with no
claim about resolution of competing nouns or semantics.

## Before committing the training budget

Require pinned F428 readers, exact F418 and F430 data checks,
replay of F428's native B forecast costs, and verified exclusions.
Require 4,441 and 1,937 eligible matched stories and 1,053 and
496 strict stories respectively. Require 1,596 and 754 stories
containing at least one held ID among the first 15. Check pilot
Full over displaced, known score and agreement cases, 2,048
balanced bag pairs, 16-ID tokenization and identical mean wires
within each syntax pair. Require Full B to complete at least
40% of syntax pairs, above the 25% independent-guess rate.
Check update and gradient paths, finite scores, frozen parameters,
wire bytes and independence from the last literal and future IDs.

Stop if training becomes nonfinite or fails its qualification.
After 4,096 updates, require each trained forecast adapter to beat
exchanging its messages by at least .02 bits on the 512 pilots.
Also require each trained reconstruction head to beat exchanging
messages by at least two percentage points in ordered accuracy.
Repeat at the terminal step. Never use report scores to stop or
select. Limit total training and main evaluation to 85 minutes.
Re-evaluate terminal checkpoints in another process. Audit inputs,
eligible examples, scoring, uncertainty and decisions on CPU.
Requalify after any changes.
