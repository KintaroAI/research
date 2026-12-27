# 00052 · Does the mixture still help on one fresh prompt at a time?

**2026-12-27** · [F00065](../00065-try-the-model/README.md)

[F00059](../00059-packed-branches/README.md) tested an exact packed count
tree and neural mixtures. Its filter carried evidence about the two neural
branches across rows of one probe. A person trying the model in a browser
will often start from a fresh prompt. Test that setting and make the real
models available in a single offline page.

## One change to inference

Keep F00059's exact 3,883,640-byte retained tree. Use both final SG Winner
branches from [F00053](../00053-long-absence/README.md). Each has 562,176
float32 parameters. Verify the input file hashes, both model hashes and
update counts, and the [F00054](../00054-tree-after-learning/README.md)
open rows. Freeze both Transformers and the count tree. No new training,
source identifier, prompt selection based on scores, tuning or closed data.

Use the 27 characters consisting of space and lowercase a through z. At
each prefix normalize each branch's logits over those characters. Give
Live and Saved equal prior weight before predicting the second character.
After observing an answer, multiply each prior by that branch's probability
of the observed character, normalize, then transfer 1/256 of each branch's
mass to the other. The resulting weights apply to the **next** prediction.
Both networks always run. The first character is input only.

Start the tree forecast uniform. Visit the root and each matching retained
suffix through length eight. Give the preceding forecast mass eight times
the number of distinct successors and add the recorded counts before
renormalizing. Continue past missing parents. Combine 75% tree probability
and 25% neural pair probability. Restart both context and prior with
each new row. Compare that prior reset to the original continuous filter
as a control. The continuous filter alone may carry weights between rows.
No character context crosses a row boundary.

## Decision on open text

Score all four F00054 probes, original and later Shakespeare and stories.
Each row contains 129 real characters. Predict targets 1 through 128, let
the neural filter observe the first seven answers too, and score exactly
targets 8 through 128. This gives 61,952 original or 30,976 later targets
per probe. The browser extends the tree to prefixes of one to seven
characters using only available suffixes. Exclude this extension from the
matched scores.

Measure loss in bits per character. **Mean pass** requires the mixture
to improve strictly on both the tree and the neural pair on the equally
weighted mean of the four probes. Separately, **every-probe pass** requires
the same strict comparison within every probe. Report each regression,
the direct effect of resetting the filter, and both individual neural
branches. Require the tree, continuous pair and continuous mixture to
match the archived SG references within 0.00001 bits per character on
each probe. A failed quality check stays in the report. Do not search
for a different ratio.

## Portability and verification

Export the exact tree and both sets of float32 weights to a self-contained
HTML file. Keep all model bytes outside the repository. Limit the editable
prompt and any continuation together to 128 characters, with no hidden
padding or truncating window. Let readers type, use illustrative prompts,
inspect all 27 choices, step or sample more letters, follow how earlier
answers affect the neural weights and examine actual matching suffixes.
Label sampling and both models' limitations. Never send a prompt to a
server.

Before accepting the page, run its JavaScript engine on the **first and
last rows of every probe**. At every prefix length 1 through 128 require
all 27 probabilities for Live, Saved, tree, pair and mixture and the
causal weight timeline to agree within 0.00000001 absolute error with
an independent float64 Python reference using the original float32
weights. Require finite normalized distributions within 0.0000000001,
identical suffix matches and counts, and the same top prediction whenever
the reference lead exceeds twice the probability tolerance. Test reset,
prefix causality, edits, invalid characters and the length limit. Check
embedded bytes against the source, verify the actual exported engine,
and test interactions offline in wide, tablet and phone layouts. Keep
any portability failure distinct from prediction quality. Use CPU only
with at most three compute threads. Repeat and archive the checksums,
results and interactive page.
