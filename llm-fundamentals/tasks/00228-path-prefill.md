# F240 · Does four-path attention work on every byte of a prompt?

**29 December 2026** · [F236 Key4](../00236-forest-paths/README.md)
· [F230 Recent](../00230-forest-frontier/README.md)
· [F228 prompts](../00228-fold-scatter/README.md)

## Decision

F236 only computed final-layer output at scored positions. Test an
all-position implementation of Key4 through the complete model.
Require fidelity on the same far pairs. Check ordinary text cost and
prompt speed separately. No training, special treatment of answer
positions, name cues, changed examples, cross-prompt reuse or exam.

Use both frozen F157 Dense readers in FP32 on the RTX 3090. Retain
the Dense and Recent controls unchanged. Use Recent for layers
one to three of Key4. In the final layer start with Recent, storing
all chronological K/V levels on the GPU. Every query in every
head chooses four distinct pooled entries with the highest dot
products before the log count bias. Skip selection while no pooled
nodes exist. Open each to original leaves, following the higher
scoring child and keeping its sibling. Follow the left child on
ties. No scan of old leaves to make decisions.

Use the original weighted Recent attention numerator and denominator
as a starting point. Remove the four chosen parent contributions and
insert the disjoint exposed entries, retaining log counts. Normalize
again. A Triton kernel can use the Recent output and log normalizer
directly. Include repeated work to rank the pooled prefix, padding,
all path steps and archive construction. At fixed head width, block
size and four starts, both the number of live entries examined and
path lengths grow at most logarithmically in context length. Scope
is parallel forward inference at 8,192 bytes. No incremental claims.

## Gates and scores

Use [these numerical gates](00228-path-prefill.json). Check original
checkpoint and report hashes, F236 on the four separate F228 far
pilots and F230 ordinary Dense and Recent losses on the 32 open
report passages. Require at least 80 Dense paired wins per start
as in F236. Check heap addresses, causal coverage, first pooling
and large merges. Compare actual attention at sampled rows with
F236 paths and a direct FP64 read of raw vectors. Disable reopening
in the reference to show that the probe detects omitted paths.
Edit unseen future bytes, require unchanged earlier predictions and
changed later outputs. Use pilot inputs only to choose between
one and two warps per program by median warmed time. Check the
chosen kernel before admission. Requalify after any source, device
or data change.

* **Fidelity** requires every paired decision and individual
  preference to match F236 Key4 on all 128 F228 far stories,
  each start, with maximum complete spelling score discrepancy
  at most 0.001 bits. This uses F236's native score tolerance.
  Report matching spelling cost, paired wins and gains over
  Recent, including F236's pooled subset.
* **Quality** requires at least five percentage points more
  paired wins than Recent, a positive lower 95% bound on both
  starts and no more than 0.005 extra bits/byte on either start.
  Use F236's gain criterion and F230's ordinary text margin.
  Use 5,000 whole-story or whole-passage paired resamples with
  NumPy seed 240. Use windows 256–287 of the open report.
* **Speed** requires at least 1.25× Dense throughput on each
  start. Report throughput against Recent too. Run all six
  permutations of Dense, Recent and Key4 after warmup. Time
  synchronized full forwards on the same 32 resident passages
  in batches of two, including data-dependent packing, searches
  and all logits. Use median within-order speed ratios. Exclude
  compilation, static geometry setup, input transfer and scoring.
  Report peak allocations and actual and padded work.

Stop before comparison on a failed prerequisite. Reload all
weights and rescore with alternate FP64 reductions. Stop as
inconclusive for incomplete coverage, nonfinite outputs, failed
verification or more than 20 minutes total GPU time. Retain any
negative outcomes. These previously used open cases test faithful
implementation and runtime. They provide no new generalization set.
