# F617 · Can two child vectors replace a fresh encoding of ABCD?

1 January 2027. One authorized comparison, one small Transformer fit on one
RTX 3090. Open diagnostic data only. Do not train E5 or a reader. Keep
the closed exam sealed. Tree warming is a separate future idea.

Hold F615 windows (120 WordPieces, eight shared), F616 membership,
questions, query vectors, chronological and similarity orders, tie
breaking, cutoffs and the 16 groups → eight pairs → four distinct records
budget fixed. Rerun F616 direct E5 for parity and timing. Compare a
normalized mean of AB and CD and one residual two-token Transformer
distilled toward the direct E5 parent. Use one child unchanged at a
singleton parent for both recursive alternatives. Store float32 parents.
No query features, raw text or labels for the two combiners at retrieval.

Train on a separate TinyStories stream in both orders. Prepare 64 training
and eight validation archives of 1,024 windows, 32,768 and 4,096 grouped
targets. Use disjoint shards and deduplicate stories between splits.
Check for exact collisions with F616 teacher payloads. Never train on
suite inputs. Seed 617. Project 768 to 128, one four-head block, MLP
width 256, zero-start residual onto the normalized mean. Optimize
cosine distance with AdamW, batch 256, at most 20 epochs, validate each
epoch, stop after three unimproved validation epochs. Select the best
trained epoch before looking at benchmark outcomes. Report validation
and transfer separately. A failed fit is a negative control rather than
evidence against recursive summaries in general.

Primary comparison is matched LongMemEval All@4 on the same 470/500,
including 14 impossible cases, with work charged over 500. As F616
moved the total by only 1–2, treat a change of at most two as small.
Report paired wins and losses, single and multiple required sessions,
retention of F615 pair wins (prior threshold 90%), actual comparisons
(under half of 503,731), write and query cost. Prefer the simpler method
when scores are within two and retention holds. Show paired uncertainty
before claiming a reliable advantage. Count preserved best previously
opened windows and source addresses separately on successes and losses.
Repeat the four F611 panels with all six systems, copy and damaged-cue
controls. No new seeds or budget sweeps.

First verify the pinned inputs and caches, direct and full-opening parity
on actual cases, ties, tails, no future data, known-good and damaged
summaries, zero-start and singleton behavior. Check for finite unit outputs,
an actual gradient and changed weights, no teacher contamination and a
damaged pairing that changes validation similarity. Stop on broken
prerequisites. Independently replay ranks and costs and verify complete
direct parity and small-history equality before interpreting results.
