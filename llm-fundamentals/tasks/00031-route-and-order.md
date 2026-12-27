# 00031 · Does the large bank need a lucky partition or order?

**2026-12-27** · [F00044](../00044-route-and-order/README.md)

F00042's 20,000 private predictors won against 200 on both final texts. The
larger bank had a slower start and 100 times the total parameter storage.
How robust is the win to which suffixes share models and which text arrives last?

## A paired check

Keep F00042's initial numbers, optimizer, number of passes, within-source
shuffles, tests, context length and batch size fixed. Compare 200 against
20,000 on a two-by-two design. The two partitions use NumPy default_rng
2742 (F00042) and 31702 for the permutation of all last-four character types.
Continue deriving each coarse route by dividing its fine route ID by 100.
A partition seed change has no effect on model initialization or training
order. Compare S → G with G → S by swapping whole phases **including their
permutations**. Retain the same additive count table and confirm its endpoint
does not depend on order. Reuse the verified F00042 primary cell.

## Decision

Use the same direction-neutral criterion in every cell. The larger bank
must acquire the first text and finish the second within 0.05 bits per character
of the smaller one, and finish at least 0.05 better on the first. Report
loss increase on the old test, relative gains, and the overlap and skew
of expert use. Require all four cells to pass before recommending the
pattern as robust to these two factors. The test cannot isolate the value
of extra storage, and does not change the corpus or initial weights.

Run the original partition in reverse first. If it fails the combined decision,
stop there. Otherwise check the second partition forward and, if successful,
in reverse. Retain F00042's failure stop after the first pass of either
phase if the model does no better than uniform, plus immediate halt for any
mismatched data, starting scores, source hash or nonfinite value. No tuning.
