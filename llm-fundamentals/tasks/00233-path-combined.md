# F245 · Can one adapted reader handle ordinary text and distant names?

[F238](../00238-recent-tune/README.md) trained Recent and
[F241](../00241-path-adapt/README.md) reopened four paths
only at the positions needed for name scores. Test both tasks
with the same actual all-position kernel from
[F240](../00240-path-prefill/README.md).

## Decision

On each start independently, require all of the following
for Key4 after 5,000 updates.

1. Win at least 80% as many strict name pairs as continued
   Dense and have positive median spelling influence.
2. Beat native continued Recent by at least five percentage
   points in paired wins, with a positive lower 95% bound.
3. Average at most 0.005 extra bits per byte versus continued
   Dense on ordinary passages.

The first two thresholds follow [F242](../00242-path-transfer/README.md).
The text margin comes from F240, applied here against matched
Dense. These are point thresholds except for the specified
paired bound. Report each part and both starts. A qualified
miss is negative. Throughput and memory are descriptive.
No alternative checkpoint, reader or data selection.

## Inputs and computation

* Pin verified F231, F238, F240, F241 and F242 records,
  setup files, code, fit manifests, terminal weights and data
  hashes. Require qualified F242 setup before proceeding.
  Keep the closed exam sealed. No training or tuning.
* Take **all 256** F242 report names and eight separate pilots
  as packed. Do not halve an available sample. At 256 stories
  a gain of 13 net pairs clears five points. With all 256
  we can preserve all 16 pages and report both 800–1,023
  and 1,024–1,279 intervening-byte bands. Check every earlier
  spelling byte is pooled at every layer-four answer query
  before opening paths. Intervening tokens could carry clues.
* Use F146 open report rows **456–487**, zero-based 8,192-byte
  windows, including one trailing byte for the last target.
  These differ from the F231/F238/F240 loss windows 256–287
  and all F242 prefixes. Other studies have used the open
  report corpus. These windows are fresh for this comparison.
* Compare frozen checkpoints at exactly 5,000 updates at
  1461 and 1462. Verify matching continuation orders.
  **Dense** uses [F231](../00231-fold-tune/README.md)'s
  Dense weights with all four layers Dense. **Recent** uses
  F238's Recent weights and native attention. **Key4** uses
  the same F238 weights, Recent in layers one through three
  and F240's unchanged one-warp final-layer kernel throughout.
  Use FP32 on the RTX 4090. No layer receives name positions.
* All readers compute every logit in each prompt, including
  name tests. Key4 chooses the four best pooled keys per head
  by dot product wherever pooled history exists. Open both
  children, descend toward the better child, retain its
  sibling, remove the parent and renormalize with group sizes.
  Keep the full indexed archive in memory. A targeted read is
  allowed only as a pilot reference.

## Check before scoring

Use the [registered setup limits](00233-path-combined.json).
Verify all packed variant spellings, hidden coverage, oracle,
reversed and fixed-bias controls. Test decision boundaries.
Require continued Dense at least half of all pairs on each
start with positive median influence, as in F242. Reproduce
archived 32-window ordinary scores of continued Dense and
Recent before using the new windows. Ensure one-byte target
alignment. On all separate pilots reproduce the F236 targeted
Key4 spelling costs using the adapted weights. Test the kernel
against direct FP64 means and attention at heap transitions,
detect omission of path updates, edit unseen suffixes to check
causality and confirm changed later outputs. Check scoring
against independent spelling reductions. Stop for any failed
prerequisite before measuring candidate outcomes.

## Scores, speed and verification

Sum the causal log probabilities of each complete candidate
under both earlier spellings. Count a win only if each strictly
prefers its matching answer. Report matching and swapped
costs, median half-shift in spelling log odds, gained and
lost pairs, both gap bands and the F242 frozen comparison.
Report average next-byte cost on all 262,144 ordinary targets,
with the first 16 positions per 128-byte block separately.
Use 5,000 paired bootstrap draws of whole stories or whole
windows with NumPy seed 245. Share draws across arms and
starts. Report 95% percentile intervals for Key4 changes
against each control, with no pooling across starts.

Benchmark ordinary prompts in batches of two on the same GPU.
Run all six reader orders after warmup, loading the correct
weights before each measurement. Time synchronized model
forwards over all 32 resident prompts per trial. Include
search, archive construction, packing and all logits. Exclude
compilation, static layout setup, weight loading, scoring
and input transfer. Use medians of within-order speed ratios
and record peak PyTorch allocation including resident tensors.
Separately trace Key4 work including repeated ranking and
padding. Restrict speed claims to this FP32 full-prompt path.

Verify in a fresh process. Recheck scores from frozen weights
with alternate FP64 reductions within 1e−6 bits per name
and 1e−8 bits per byte per passage. Recount independently on
CPU, including decisions, intervals, work and timing summaries.
Retain raw times without re-timing on replay. Missing evidence,
nonfinite scores, failed verification or a command exceeding
ten minutes is inconclusive. No additional study in this plan.
