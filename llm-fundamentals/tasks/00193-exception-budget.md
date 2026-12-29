# F205 · Where do eight exceptional keys help most?

**29 December 2026** · [Study](../../TREE_RESEARCH.md) · [F178](../00178-attention-replay/README.md)
· [F183](../00183-attention-allocate/README.md) · [F188](../00188-search-exception/README.md)
· [F203](00191-attention-idle.md)

F183 found little room to share a budget among heads. Instead, let
eight regions in one head share eight exception slots. Can spending
two on an informative region and none on a quiet one preserve rare
details and improve ordinary attention at the same final slot count?

## Read and index

Use the F178 normalized Q and K and original V on CPU. Replay all
layers and heads from validation row 0 and report row 32 of the
two frozen F157 readers. Feed 64 packets of 128 successive records
per head. Read at each packet end including self. Use the F203
Immediate layout. Keep the latest two packets exact. Fold older
packets into binary roots by carrying adjacent equal sizes.

Each root gets 16 final attention entries. Time16 uses consecutive
means. Immediate uses eight chronological groups with one exception
and one remaining mean each. A leaf chooses the farthest key from
each group mean. A parent picks between the two child winners by
distance from the combined group mean. Carry the original paired
value. Prefer earlier tokens on ties.

All other arms keep **two candidates** per group. Leaves compare
16 raw keys. A parent compares four child candidates. Carry only
the top two by squared distance from the new mean. Retain absolute
addresses. Keep eight exact winners and eight remaining means for a
read, weighted by their counts so that every record votes once.
The other eight candidates are real index overhead. Discard old
raw data. No global search over past keys or rescanning large groups.

Compare two ways of scoring the 16 candidates in each root.

* Key uses their squared distance from the group mean at insertion.
  Cache the allocation for every exposed root.
* Query uses current query-key dot products. Score 16 candidates at
  each read and reuse the eight selected logits. Charge the other
  eight probes and rebuild the remaining means.

For **each** score, Fixed takes one winner per group. Random reserves
eight of the 16 seats uniformly without replacement. Pool assigns the
seats to the eight highest scores, up to two per group. Shuffle
permutes Pool's group counts. Random and Shuffle still take the
best candidates inside each assigned group. Draw each permutation
from NumPy's default generator with seed words 205, zero-based
layer-head index, first packet index and root width in packets.
Use the same permutation for both scoring methods and both starts.
The matched Fixed control isolates the effect of sharing from that
of a larger candidate bank.

## Checks and scores

Before scoring, verify F178 hashes, every native read against dense
FP64 within 1e-5, value sign corruption, suffix causality, a synthetic
positive and damaged control and an independent audit of all ten
arms. Stop on failed admission, nonfinite results or 15 minutes per
command. No training, checkpoint access or closed exam.

For the controlled retrieval task, place eight identifiable signals
in the oldest 4,096 records before a 256-record local window.
Test four simultaneous pairs on each prefix. Each question matches
two independent keys and needs the signs of **both** value channels
with magnitude above 0.4. Require the paired result again after
flipping the signs. Compare two signals together in each of four
groups, one per group, and the clustered case with larger
query-irrelevant outliers in the four quiet groups. Use 16 layouts
and four pairs per layout per setting, seed 205, with a separate
admission layout. Show all three settings. This is a controlled
test of representability, independent of text semantics.

Primary per report start is pooled relative RMS error over all
16 heads at packet ends 32–64, 528 reads. Divide summed squared
errors by summed squared dense output norms and take the square
root. Report validation separately, per-layer scores and the 132
late reads with highest dense probability on a single old key.
Use head then time order on ties. Report their probability range,
RMS error, how often that key survived the candidate bank and how
often it reached the final vote. These labels stay in the external
scorer. A large attention peak need not encode a rare fact.

Test KeyPool and QueryPool separately. Advance each only if both
report starts reach error at most 0.25 and improve error by at least
2% relative to each matched Fixed, Random and Shuffle. Require no
regression versus Immediate and Time16. On the 132 peak reads allow
at most 0.01 absolute error regression and no fewer direct hits than
the matched Fixed. Require at least 58/64 controlled pairs in each
of the clustered and spread settings. The distractor test is a
stress diagnostic. Report negative outcomes and the two contrasts
separately. No speed, language quality or generalization claim.

## Work and verification

Record total vote slots, candidate probes, discarded probes, address
reads, candidate creation and rejection, entries used only in parent
merges, allocation comparisons and random draws. Count estimated
arithmetic separately for means, distances, residuals and attention.
Record raw, candidate and address storage and peak live numerical
payload including overlapping carry inputs and output, cached
readouts and explicit streaming workspace. Exclude fixtures, answer
logs, Python metadata, allocator and transient library buffers.
Use one NumPy thread and rotate policy order across heads. Time
construction and query service separately including instrumentation.
The index uses linear total merge work and logarithmically many
roots per read at fixed width. The full scorer and static verifier
run outside that budget.

Reconstruct all groups, candidates, positions, choices, counts,
work and memory from raw ranges independently. Recheck dense and
compressed answers within 1e-10. Verify timing coverage, both
decisions and the controlled pair scores. Only two previously
inspected passages. Earlier layer outputs and future queries stay
frozen throughout.
