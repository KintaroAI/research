# F544 · Can a small memory head replace extra language model passes?

[F531](../00531-recsa-stream/README.md) found a predictive benefit
from weighting two or three language model forecasts. The two-view
reader took 11.7 times the time of Recent, including retrieval.
[F537](../00537-recsa-selective/README.md) declined many calls but
transferred poorly to RareKeys. Try a different interface to
memory. Run the original language model on recent text **once**.
Let a small attention module read just two retrieved records and
put probability directly on their subword IDs. It can also decline.

## Primary question

Can a word-level pointer retain useful next-word gains after an
interruption while limiting the harm on ordinary missing sources?
Compare an attention pointer with a word-frequency control, a wrong
pair of passages, and F524's three-view Utility. Score the same
prefixes, target subwords and two older memories on the main test.
The additional reader is trained. The original language model and
locator remain frozen.

## Learn from open stories

Use F257 training text and F441 paragraph markers. Use one 352-ID
window per interval, at least two positions inside the boundaries,
seed 5441. Train on 32,768 occurrences from IDs 0–300M, reserve
4,096 occurrences from the rest. Exclude repeated records, repeated
questions, any exact record or question in F478, and repeats of
F478's 32-ID target strings. Verify each split before training.
Store 128, skip 96, observe 96, predict the next 32 sequentially.
In both fit and validation use F370's frozen Random writer on the
two halves of the record, adding their directions as in F439.
Use the matching F370 question encoder.

Make a retrospective training search over **other** paired examples
and the actual earlier passage. Score all records within a split in
FP32 blocks. For each story construct one pair of top candidates
with the true record eligible and one with that single record ruled
out. Use identical candidates on both when the source places below
second. There is no forced positive. This is a one-time dense
training operation. It neither bounds live search cost nor simulates
an exactly identical distractor distribution to deployment.
Keep evaluation archives completely separate. At prediction time
only F478's actual selected passages are available.

## Matched queries

Use F258 terminal, four layers, its exact BF16 recent forecast and
final normalized hidden state. The first forecast sees 96 subwords,
the last 127. A candidate is always in the past. No loss, address
label, spelling of the unobserved word or source availability enters
the head. The two passages are a set, with no candidate index
indicating which should win. Use their frozen cosine to the question.

For each token position t mix Recent with the distribution of the
256 memory IDs weighted by attention. Sum the mass at repeated IDs
and give other IDs zero memory mass. The mixing coefficient is a
learned sigmoid. Train log likelihood of the real next subword.
Evaluate all vocabulary probabilities at test. Neither test accuracy
nor previous labels set a threshold. Include both experiments below.

* **Count** has a uniform pointer. The mixture gate reads the current
  hidden state, two sorted cosine scores and recent forecast entropy.
* **Pointer** uses the same gate inputs. Its 64-dimensional query
  comes from the current F258 state. Each key can use normalized
  frozen F258 embeddings of the stored token and its predecessor.
  No predecessor crosses a record boundary. Add learned scalar
  weights on the record cosine and the equality of the stored
  predecessor to the current last visible ID. Normalize once over
  all 256 slots. The gate maps the 259 inputs through a 64-unit
  GELU hidden layer to one logit, with output bias initialized at
  −5 and zero final weights. No updates to F258 or F370.

Use a fixed seed of 5441 for network initialization and 5442 for
batch order. Both heads see the same 16 passes of 65,536 training
rows in batches of 128 for 8,192 steps. AdamW with weight decay .01,
norm cap one, peak .001 after 256 steps then cosine to .0001.
Evaluate at 0, 512, 2,048, 4,096 and 8,192. Select separately on
minimum held-out mixture bits, excluding the initial state. Stop
on nonfinite values or validation harm above .05 bits per subword
at 512, 2,048 or 4,096.

## Forecast and controls

On F478 RareKeys reuse F524's exact pairs and case order. Compare
Recent, Count, Pointer and the archived Utility over 3,072 open
stories on both present and missing banks. Also compare Wrong,
which supplies Pointer with another pair rotated halfway through
each bank and recomputes that pair's cosine against the actual
question. For the secondary Fold test, use F538's first two wide
choices on the same questions. Neither head sees an availability
flag. Score all subwords, including those absent from both passages.
Report exact first choices, costs on repeated and other IDs,
gate sizes, the fraction of harmed stories, and per-story changes.

Use average savings in bits per predicted subword relative to Recent.
Balance present and missing equally. The primary comparison uses
RareKeys. Require Pointer to retain at least 60% of Utility's balanced
gain, save at least .010 bits when present, exceed both Count and
Wrong by at least .003 balanced bits and cost at most .003 extra
bits on missing sources. Require positive lower 95% limits on gains
versus Recent, Count and Wrong, and upper missing cost at most .003.
A point miss is negative. If only bounds miss, call it inconclusive.
Report Fold separately, requiring .010 present and the same missing
and Count/Wrong criteria without the Utility ratio. Use 5,000
paired bootstraps within shard, seed 5443, keeping both banks and
all 32 subwords together.

No speed claim without matched end-to-end measurement. Report reader
positions, additional parameters and pointer work separately.
Verify causal prefix invariance against mutations of future tokens,
slot order invariance within numerical tolerance under candidate
exchange, a planted copy fixture, normalized distributions, gradient
updates, disjoint training/validation and deployment, and all 6,144
original Recent forecasts. Require at least 30% of trials in the
validation bank to have their source in the top two **when eligible**
before training and supplied-address benefit of at least .02 bits
on F478. Verify every checkpoint, actual forecast, and decision in
a fresh replay and independently reconstruct target costs, top
choices, budgets and intervals on CPU. Keep the exam sealed.
