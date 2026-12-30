# F408 · Does retrieval still help when the tree stores only 96 bytes?

[F392](../00392-subword-donor/README.md) found a useful earlier
passage, then read the original text. [F398](../00398-subword-twinroots/README.md)
read a 96-byte message within a known record. Test the combination.
Can we read plausible context from a learned root, price it, and gain
most of the exact reader's advantage? Does it beat a literal tail?

## Access and controls

Freeze all 7,680 learned shortlists, queries, and 32-ID target
sequences of the F386 Tree Two evaluation. These are 3,840
open stories once with and once missing the earlier 64-ID source
in a bank of 24,576 passages. Use the stored 128-coordinate
FP16 search keys from exact text at write time, 256 bytes per
passage, common to every method. Index nodes are also common.
The memory budget below counts the payload only. Never let
presence, answer IDs, or story membership affect reading.

Construct the following three payloads for every distinct passage
in the banks before any reads. Every subsequent operation uses
the decoded payload. For each scheme use two candidates, the
same F386 decision rule and the same frozen F258 reader with the
F392 Soft mixture over the selected view and the protected suffix.
The recent 96 IDs remain exact. Score 32 targets by conditioning
on prior true IDs only.

* **Exact** stores all 64 IDs, 112 bytes fixed at 14 bits each.
  Also serialize and unpack the same data with F374's lossless
  Huffman code, charging for the length fields and the shared
  10,000-byte codebook. This variable-length reference uses the
  same predictions as Exact. Include a four-byte offset per row
  for direct access. Report average and maximum length.
* **Root** writes F367 Hybrid 64-ID messages to 96 bytes.
  Retain just that root, open its descendants and decode 64 IDs.
* **Tail** keeps 54 exact IDs in 95 bytes at 14 bits each. Omit
  the oldest ten. Evaluate each 32-ID group of the 96 observed
  IDs directly following this shorter prefix. Keep the same
  thresholds. A shorter view can also change calibration.

For each compact scheme include a diagnosis using the original
exact winner and acceptance decision, changing only the presented
text. This requires exact access during selection and is separate
from the primary deployable comparison. Report changed winners,
gate agreement, and how often a present source actually wins.

## Decision

Success requires Root to retain at least 80% of Exact's mean
savings relative to the suffix alone on present trials, and
positive savings against the suffix. Require positive paired
lower bounds on both contrasts, Root minus 0.8 Exact and Root
minus zero. On missing trials require mean savings and its
lower bound above −0.001 bits per ID. Test Tail by the same
rules. Compare Root directly to Tail, and report estimated cost
of changing decisions versus reading the same winners. Use
5,000 NumPy paired bootstrap draws over the 3,840 stories with
seed 4081, conditional on this bank. A failed point threshold
is negative. A failed bound alone is inconclusive. Predictive
use, faithful text recovery and bytes are separate questions.

## Validate before measuring

Reproduce F392 decisions and costs, check the two candidates'
prices on 32 examples, F367's bytes and decoded outputs on at
least 64 records, and both literal round trips. Verify unchanged
earlier costs after late target changes. Test mixture identities,
paired decisions and payload lengths. Preflight uses no new
report comparisons. Repeat the full scoring, reopen and verify
saved arrays, then recount payloads, decisions, mixtures and
intervals on CPU. No training, closed exam or calibration.
Use GPU 1. Stop at failed setup or replay. Allow 44 minutes.
