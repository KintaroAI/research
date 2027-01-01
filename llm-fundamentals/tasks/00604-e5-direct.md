# F616 · Read ABCD in one frozen E5 pass

1 January 2027. Stage two requested after the short-window comparison.
Use the verified F615 tokens, E5 vectors and queries. CPU retrieval,
one RTX 3090 for direct ABCD encoding. Open suite only. No training,
other encoder, generation, private data or closed exam.

Keep the two lower levels exactly as measured in F615. Group each
successive two pairs in each order into a group of up to four windows.
Read the original WordPieces together in one E5 passage encoding. Never
encode the pooled children as the top vector. Preserve each group's
members but restore original input order inside the text, particularly
for Group. Merge only real overlaps of eight IDs within consecutive
windows of one record. Separate different records and disjoint spans
with the existing separator token. Keep duplicate addresses and the
short final group. Record contiguous, mixed and truncated cases.
Reject overlong text. Check token IDs directly against the underlying
text. Four full adjacent windows cover 456 content tokens. Four separate
ones use up to 480 plus three boundary separators, prefix and specials.

Score every ABCD node with the same E5 question. Open at most 16
groups, then the best eight AB pairs among their children, then score
all surviving windows. Keep up to four distinct source addresses. Ties
favor the earliest original window. Verify the list of original windows
and pair scores is unchanged whenever the upper stage opens everything.
This comparison measures the combined effect of a direct encoder and
an additional pruning decision. It cannot isolate the effect of a
different top summarizer.

Primary measure on the same LongMemEval archive is retention of complete
retrievals at four from the short two-level version, per order. Target
at least 90% of those wins while using half or fewer vector comparisons
than the short flat scan across all 500. Also show retention of short and
original flat wins. Keep all 470 eligible requests, the 14 impossible
cases, and report missing evidence separately. Measure paired gains and
losses and determine which original results lost a required record before
pair selection, before final ranking, or only during ranking. Report
working index cost and distinguish encoder, construction and hot retrieval
times. Check the entire F611 suite and both rotated NoLiMa sizes.

Before the full run require source hashes, exact F615 cache and output
identity, full-opening parity, odd tails, cutoff, ties, repeated spans,
a planted late cue affected by changing the final window and a damaged
summary with the original leaves unchanged. Stop on any hidden data,
overlong or lost tokens, broken address, parity or scoring. Check both
full and reduced precision on the actual inputs (minimum cosine .999).
Verify all returned rankings and costs independently using the saved
vectors. No speed claim from counts. Retain negative results.
