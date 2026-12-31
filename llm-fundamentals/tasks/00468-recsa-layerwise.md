# F480 · Should every layer search the whole history?

[F435](../00435-recsa-length/README.md) trained both models at 4K.
The tree retained 63 intact 16K pairs against Dense's 17. It also
lost .06414 bits per subword at 4K. Reserving more recent branches
in every layer cost name recall in [F427](../00427-recsa-local/README.md).
Separate the jobs by layer. Do two layers doing exact local work
and two with unrestricted tree reach preserve both advantages?
The alternative explanation is that exact local attention alone
solves these questions. Include a reader with no global layers.

## Controlled comparison

Use the frozen F415 pools, F420 Learned-800 starting Transformer
and F435 Long training function, identical 16,384 updates on 4,096
targets, optimizer, checkpoints, report windows and panels. The
only change to the tree reader is attention in selected layers.
T means the original chronological tree with learned pooling.
L uses exact causal attention within consecutive 128-ID blocks,
including the entire preceding block if present. Apply the same
absolute rotary positions as Dense. Implement by batching pairs
of blocks and keeping the later half, plus one causal first block.
The discarded work counts. No dense sequence-wide attention matrix.
The implementation need only support our block-aligned lengths.
Training starts from identical weights, including for Local.

* **LocalFirst** uses LLTT in forward order. This is primary.
* **TreeFirst** uses TTLL at the same structural cost.
* **Local** uses LLLL. Four local layers cannot use material
  from more than four blocks before the query block. Confirm
  the two scores become identical across the edits in every
  such case. Report pairs solved inside and outside this reach.
* Compare to TTTT and DenseLong from F435. Dense is a quality
  reference with a different 800-update history.

Score F435 original 512, the same 128 before and between placements
at 4K and 16K, and short, long and final 1K cost on ordinary text.
Use only terminal checkpoint decisions and 5,000 paired percentile
resamples with replacement over stories or 4K windows as in F435,
seed 4352. Give 95% intervals. Record optimization time and memory
descriptively only. Do not infer long-context speed from these runs.

## Decision

For a practical improvement over the full tree require at least
.03 bits saved per ordinary 4K target with a positive lower paired
bound, no more than .03 extra at 1K, and at least 90% of the tree's
paired wins each on Original, 4K Lead and 16K Lead. Test separately
whether the 4K dense gap is at most .02 bits while meeting those
requirements. Report all arms. To attribute benefit to global
layers require ten more strict wins with a positive lower bound
against Local on the 512 original questions and no more than .03
added bits at 4K against Local. Require at least five of those wins
beyond Local's possible reach. Report interrupted counts without
making them part of this local-quality test. Judge LocalFirst
independently of TreeFirst. Treat point misses as negative and
interval misses alone as inconclusive. This is development evidence
from one initialization and a reused panel.

## Stop and verify

Before training reproduce baseline F435 counts, data, rates,
initial tree validation and predictions, check the local layer
against a literal mask including backward gradients, and test
future isolation, full tree equivalence, and one update per arm.
Stop on data failure, a changed pool, a nonfinite gradient or a
validation above four bits. Check each saved validation point,
terminal arrays and source hashes by fresh replay. Independently
audit all counts, local reach, paired comparisons and gates on CPU.
No use of closed data.
