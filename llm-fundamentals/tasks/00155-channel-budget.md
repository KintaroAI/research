# F167 · Is it better to use a smaller ordinary Transformer?

**29 December 2026** · [Full-width study](../00166-channel-stories/README.md) · [Timing](../00165-channel-cost/README.md)

## Why another control

[F165](../00165-channel-cost/README.md) showed a step speedup against
a wide Dense model. Cycle also had far fewer parameters. Here we ask
whether retaining the wide residual stream is useful compared with
reducing the entire model. Both readers keep ordinary causal attention,
including access to every earlier byte. This comparison deliberately
changes head count and width. It complements the fixed-width test.
At registration the first Cycle scores were available. The rest of
F166 was still running. No compact-baseline results were available.

## Controls

Use the exact F166 corpus, examples in order, paired seeds 1461
and 1462, byte-level loss, schedules, AdamW graph, 4 × 512 inputs,
20,000 updates, validation intervals and stop conditions. Fit Dense
at the closest multiple of 128 channels to equal parameters for each
combination. On each GPU use ascending widths on the first start,
descending on the second. Use the frozen F166 records as the wide
comparators. All reads use 64-wide heads, four layers and fourfold
expansion. This leaves no tuning based on the compact fits.

| GPU | Wide width | Wide maps | Dense width | Wide parameters | Dense parameters |
|---|---:|---|---:|---:|---:|
| 3090 | 1,024 | Cycle and Fixed | 384 | 6,572,032 | 7,183,104 |
| 3090 | 1,024 | Butterfly | 512 | 12,863,488 | 12,723,200 |
| 4090 | 2,048 | Cycle and Fixed | 512 | 13,144,064 | 12,723,200 |
| 4090 | 2,048 | Butterfly | 768 | 29,921,280 | 28,521,984 |

Add Dense 1,024 on the 4090 as a separate **time** comparison for
Cycle 2,048. F165 found 10.18 and 9.55 ms per step respectively. A
fresh pair checks that the smaller model's learning holds on this
device. The 512 fits also appear on both GPUs. Avoid any cross-device
speed calculation. Report the exact parameter and time ratios.

## Admission and evaluation

Require matching F165 reader, F166 training code, data, rate and index
hashes. Independently regenerate starts. For Dense only the number of
heads may be a non-power of two. Check the width extension against
the original Dense at 512 and 1,024, and check initial predictions at
every width against direct matrix products and explicit softmax. For
each reader and GPU pair repeat the F166 native prefix, distant input,
normalization, score controls, graph update parity and tiny-batch
learning checks. No main training until all gates pass. Stop under the
F166 criteria or at 25 minutes per GPU. Use the exact same training
timer as F166. Results are sequential, with no competing jobs on the
measured card. Runtime differences below 10% are descriptive.

Verify all completed checkpoints on the original card by independent
FP64 log scoring over all 1,048,576 open report targets, with identical
accuracy and error within 1e-5 bits per byte. Independently check short
FP64 logits, recorded steps, rates, loss and gradient
arrays, held-out inputs and saved records. Require F166 verification
before making comparisons. Keep a failed fit visible. No closed exam.

## Decision

Primary pair is Cycle 2,048 versus Dense 512 on the 4090. The other
parameter matches and the time pair are secondary. Require a usable
Dense baseline below 1.5 bits per byte. A practical win for the wider
reader requires at least 10% less elapsed training time at most 0.05
bits per byte worse, or at least 0.05 bits per byte better at up to
10% more time. Both starts must satisfy a criterion. Apply the same
rule in reverse to identify a clear win by compact Dense. Otherwise
report a tradeoff or uncertainty. Keep signed gaps and first observed
validation crossings of 1.5 and 1.2 bits per byte. This is a short
training budget, with one shared learning-rate schedule. Larger
vocabularies and longer contexts may change the comparison.
