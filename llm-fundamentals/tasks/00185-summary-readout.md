# F197 · Where does the reader confuse letters across a space?

**29 December 2026** · [Original failure](../00193-latent-edits/README.md) · [Replacement](../00194-latent-pair/README.md) · [Memory hypothesis](../../LEARNED_SUMMARIES.md)

A frozen reader accurately restored 89.86% of unseen eight-byte groups
in ordinary stories. Yet it recovered only 252/1,024 instances of
`big cat.` and 163/1,024 of `new dog.` after arbitrary 120-byte prefixes.
Before using these phrases for edits, test whether the two failures
persist with a different way of reading the same one-vector memory.

## Inputs and readouts

Freeze F157 Dense 1461, its layer-two F190 Ordered codec and F191
Ordered recipient. Verify their weights against archived hashes.
Use the exact F194 alignment, input scaling and six suffixes. From
rows 2–17 of the F146 validation stream at 8,192 bytes per row,
take 1,024 consecutive 128-byte blocks. Keep the first 120 bytes of
each and either leave the original eight-byte ending intact or set
it to each of `big cat.`, `red cat.`, `big dog.`, `red dog.`, `new cat.`
and `new dog.`. Use the same conditions on fresh report rows 368–383.
These are diagnostics on controlled, sometimes unnatural, continuations.
The original language model may already know the word combinations.
No closed exam, word arithmetic or parameter updates to old models.

Fit two copies of a pointwise byte classifier on the last eight
positions of natural 128-byte blocks in training rows 128–255. The
interval matches F191's 1 MiB training text. Here the context resets
at each 128-byte boundary and each example has a fixed position. Use
the same normalized coordinates for both. One copy sees the source
states. The other receives only states reconstructed from the F190
message. The classifier sees one state at a time, with no positional
input or cross-token mixing. Use LayerNorm, a 256-to-256 linear layer,
GELU and a new 256-byte readout. Seed 1971 for both copies. Fit 1,000
AdamW updates on identical batches of 128 endings. Use FP32, 0.001 peak
learning rate, warmup through update 50 and cosine to a tenth, weight
decay 0.01, betas 0.9 and 0.95, gradient clipping at one. Keep the final
fit. Log natural validation accuracy at 0, 250, 500 and 1,000. Also
apply each probe to the other representation. Compare all routes to
the original F191 recipient. That recipient was fit with a different
architecture, more targets and longer contexts. Changes in its errors
cannot by themselves be attributed to one of those factors.

## Admission and decision

Before scoring report data, fit the raw probe as a calibration control.
Require at least 95% natural validation bytes and 75% exact endings
**on each phrase**, using the prior control threshold. Require at least
0.5 loss of natural byte accuracy on rolling output positions by one,
reproduction of all six F194 exact counts within 0.5 percentage points
on a 3090, matched initial parameters and verified updates. Check exact
and byte scoring independently, and test that changing another example
cannot affect a probe answer. Stop at failed admission, nonfinite
outputs or three minutes per command. Repeat direct qualification on
report data. A weak source path makes the result inconclusive.

Report whole-ending accuracy, individual byte accuracy, position errors
especially slots 3 and 5 and direct confusion counts. Count all examples.
The replacement qualifies if it also reaches 75% exact on every report
phrase and recovers at least 20 percentage points over F191 on each of
the two formerly failing phrases. This demonstrates a usable alternative
readout at one fixed alignment. If both probe routes fail on a pair,
inspect joint errors before inferring lost information. Never equate
a weak probe with proof that a code erased a letter.
