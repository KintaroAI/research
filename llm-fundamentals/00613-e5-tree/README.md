# F613 · What survives when a tree chooses which E5 passages to read?

[Comparison page](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/index.html) · [Plan](../tasks/00601-e5-tree.md) · [Flat retrieval](../00612-e5-retrieval/README.md) · [Rankings and costs](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/) · [Suite](../../MEMORY_EVAL.md)

**The similarity tree saved 61.2% of LongMemEval comparisons and kept
345 of 392 complete retrievals.** That is 88.0%. The target required
353. Nine new wins brought the total to 354, hiding the shortfall if
we had compared only totals. Of its 47 losses, 43 had already lost a
required session before final ranking. Even a perfect final selection
could retain at most 349 on those candidates.

**Verified negative result · 1 January 2027.** Source `exp/00613`, tested
search code at `2e128031`. One fixed configuration and an equal-width
chronological control. These are open evidence retrieval adaptations.
We used no training, public answer generator or closed exam.

## How the memory works

1. Receive the same ordered text and the same cue as [F612](../00612-e5-retrieval/README.md).
   Reuse its verified E5-base-v2 vectors, including one per short
   observation and overlapping 480-WordPiece windows for long ones.
   Each still points to the original full record. The same frozen
   encoder produced all the cues. No gold metadata reaches the index.
2. At a changed snapshot, use the [F444](../00444-recsa-index/README.md)
   [binary partitioner](../dev/recsa_partition.py). **Group** repeatedly
   splits a set in half by projection along the line between two distant
   members. **Time** splits by observation and window order. Each node's
   continuous summary is the normalized sum of its descendant unit
   vectors. Every window has equal weight. Longer records can influence
   more nodes. Leaves store exact copies of the input vectors.
3. Start at the root. Compare the question vector with the children
   of surviving nodes. Carry forward up to eight branches per depth.
   Break ties by earliest original descendant. At the last level, use
   every scored leaf under the survivors, at most 16. Collapse windows
   to the best score for each address, then return up to four original
   records. No backfill, training, adaptive widening or second search.
4. Compare with the scan on the same inputs and score questions before
   the next observation. In this test the internal vectors select which
   passages reach ranking. We did not feed them into a language model
   or train a decoder to reconstruct text.

## LongMemEval S

The primary requirement was 90% retention of complete flat successes
at half or fewer vector comparisons. A speed claim also required a
lower median query time. The 470 eligible questions include 14 with
more than four sources. Work counts all 500 questions, including 30
with no evidence. No E5 system returned an empty list on those 30.
Any@4 needs one labeled source and All@4 needs every one.

| Retrieval | Any | All | Kept of 392 | Lost | Added | Vector comparisons | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 455 | 392 | 392 | 0 | 0 | 133,692 | 0.233 |
| Group | 432 | 354 | 345 | 47 | 9 | 51,817 | 0.301 |
| Time | 433 | 337 | 332 | 60 | 5 | 51,363 | 0.286 |

The [word index](../00611-associative-memory/README.md) found complete
evidence on 351. Group used 38.8% of flat comparisons. Time used 38.4%
and retained 84.7%. Both missed the joint target and took longer on
these histories. Timings include cached search, validation and returned
text accounting. Encoding was shared and measured separately in F612.

**Where the lost questions went**

* Group retained 147/156 one-source and 198/236 multiple-source wins.
  Time retained 138 and 194. For the seven flat four-source wins Group
  retained three. By LongMemEval category, multi-session All fell from
  89/121 to 75 with Group and 74 with Time. Temporal fell from 94/127
  to 83 and 74. Updates fell from 69/72 to 61 and 62.
* Of the 500 questions, Group returned fewer than four addresses on
  84 and Time on 245. However, **45 of Group's 47 losses filled every
  slot**. Opening more branches only when a list looks short can repair
  at most two of these losses. Time filled all slots on 34 of 60 losses.
* For Group, 43 losses lacked at least one required record among the
  leaves reaching the ranker. On the other four, an address survived but
  a higher-scoring window could have been pruned. Time lost all 60
  upstream. Over the 470 eligible cases the ranker received windows for
  all sources on 366 Group and 338 Time cases. Each included one with
  five sources, leaving maximum complete returns of 365 and 337.
* [Post hoc overlap](overlap.py) among the 392 successes gives 306 kept
  by both, 39 by Group alone, 26 by Time alone and 21 by neither. With
  perfect hindsight, picking either finished list could keep 371/392.
  Combining both terminal pools could cover 375/392 before ranking.
  These are upper bounds using labels. Running both searches cost
  103,180 comparisons, 77.2% of the scan. No deployed selector was tested.

## Other panels

| Task | Eligible | Flat any / all | Group any / all | Time any / all |
|---|---:|---:|---:|---:|
| MuSiQue-Ans dev | 2,417 | 2,273 / 633 | 2,274 / 632 | 2,274 / 633 |
| LoCoMo-Plus Cognitive | 401 | 26 / 1 | 33 / 1 | 34 / 2 |
| NoLiMa host, 16 | 58 | 42 / 42 | 42 / 42 | 42 / 42 |
| NoLiMa host, 256 | 58 | 18 / 18 | 21 / 21 | 9 / 9 |
| NoLiMa isolated, 16 | 58 | 16 / 16 | 16 / 16 | 16 / 16 |
| NoLiMa isolated, 256 | 58 | 5 / 5 | 2 / 2 | 5 / 5 |

* MuSiQue Group lost one two-hop question. Time kept all flat wins.
  Both retrieved only five complete four-hop chains out of 405.
  Small archives cost more to traverse. The scan scored 48,320 windows
  versus 100,556 and 101,022 vectors including summaries. Group delivered
  every supporting address to ranking on 1,481 questions, of which 632
  were complete at four. Here selection still matters.
* LoCoMo-Plus Group kept the one complete pair, Time added an interrupted
  state pair. Neither recovered an adjacent pair. The same two trees
  spent 47,819 and 47,581 comparisons versus 236,501 for the scan.
* Fixed NoLiMa kept the first 16 records identical. All got 16 at short
  range versus one after rotating questions to unrelated templates.
  The F611 random sample also got 16. At 256 the rotated counts were
  all zero. Of the five intact flat wins, Group kept one and added one,
  Time kept two and added three. Distinctive wording, early placement and
  repeated templates limit inference. Host-line changes confound length.

| Generated probe | Eligible per size | Flat All | Group All | Time All |
|---|---:|---:|---:|---:|
| MQAR with fixed copy reader | 8 | 7 / 7 / 6 | 7 / 6 / 5 | 7 / 6 / 7 |
| Bridges | 2 | 2 / 2 / 2 | 2 / 1 / 1 | 2 / 2 / 0 |
| Revisions | 4 | 4 / 4 / 4 | 4 / 4 / 1 | 4 / 4 / 1 |
| Chains | 3 | 1 / 1 / 1 | 1 / 1 / 0 | 1 / 1 / 0 |
| Constraints | 2 | 2 / 2 / 1 | 2 / 2 / 1 | 2 / 2 / 2 |

In each cell the archive sizes are 16, 256 and 4,096. Some questions
arrive earlier. Seed 610. MQAR exact answers with evidence fell from
24/24 for the notebook to 20 flat and 18 Group. Time got 20 with one
loss and one gain versus flat. Only this scripted copy test checks answers.
These small generated probes are diagnostics.

## What the speedup costs

The [timing check](../dev/e5_memory/tree_timing.py) alternated two real
bridge questions on fixed indexes. Each method used 20 warmups and 200
timed calls per size in shuffled method order, seed 613. Each pair of
numbers is p50 / p95 in milliseconds on an AMD EPYC 7702P with one
OpenBLAS thread. Includes cached cue lookup and ranking, excludes
encoding, writes and the evaluator. Repetition improves timing precision
without adding new questions.

| Records | Flat comparisons | Each tree | Flat ms | Group ms | Time ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 30 | .030 / .037 | .086 / .104 | .086 / .104 |
| 256 | 256 | 94 | .154 / .178 | .180 / .204 | .179 / .204 |
| 4,096 | 4,096 | 158 | 2.557 / 2.755 | .339 / .376 | .338 / .365 |

At 4,096 Group searched about 7.5 times faster, kept the indirect cue
and lost the literal cue. Time missed both. The original bridge write
costs were 15.9 ms flat, 494.6 ms Group and 257.4 ms Time. The live
arrays occupied 12.03 MiB flat versus 60.14 MiB per tree. The trees keep
the input matrix and store float64 copies at the leaves as well as
float64 summaries and integer indices. This includes no Python objects,
text, shared cache or build temporaries. The separate median cost of
encoding a fresh question was 5.98 ms. End-to-end latency remains open.

Across LongMemEval the mean returned bytes were 47,640 flat, 44,652
Group and 39,337 Time. Total cached writes were 404 ms, 8,904 ms and
5,496 ms. MuSiQue returned 2,044 bytes on average for all three.
See the [page](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/index.html)
for all panels. A query scores at most 16 vectors per binary level.
Construction revisits all windows at each level. This implementation
rebuilds at changed snapshots. It provides no cheap per-token append.
Every scored vector is charged, including a singleton rescored at
the last level of a ragged tree.

## Verification and reproduction

[Makefile](Makefile) · [Tree](../dev/e5_memory/tree.py) · [Group](../dev/e5_memory/group.py) · [Time](../dev/e5_memory/time_tree.py) · [Tests](../dev/e5_memory/test_tree.py) · [Replay](../dev/e5_memory/verify_tree.py) · [Paired checks](../dev/e5_memory/tree_audit.py) · [Page](page.py)

Use the topic venv with NumPy 2.4.2 and the [pinned suite](../../MEMORY_EVAL.md).
The inputs are the original F611 and F612 logs, text sources and the
F612 vector cache. Run from the repository root on CPU.

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00612/vectors" "$work/vectors"
TMPDIR=/dev/shm make -C llm-fundamentals/00613-e5-tree all \
  CACHE="$work/vectors" OUT="$base/exp_00613/reproduction"
```

The original ran the check, scoring, verification and timing targets,
then the overlap analysis and page. Use local cache copies for timing.
The six source hashes, all four input digests, F612 matrix and mapping
hashes and metadata matched. Full-width parity passed for each first
history per family and size. Small cases, cutoffs, duplicates, empty
prefixes and ties passed. A first damaged fixture could retain address
32 by sharing a parent with an earlier address. We corrected the test
to target the parent that loses a tie. Rotating the parent messages then
removed the planted hit in both arms. No scoring code changed for it.

Independent replay reconstructed intervals without the child tables and
matched all 7,274 logged rankings, metrics and work counts. It shares
the F444 partition builder, cached embeddings and source loaders. A
second reviewer checked the paired logs and failures. Each panel includes
`visited.jsonl` for the original addresses reaching final ranking. See
`summary.json`, `overlap.json`, `timing.json` and the cue rotation logs.
The closed exam remains sealed.

**Next proposal** · Widen only Group from eight branches to ten. With
at most 278 windows across these histories, there are at most nine
levels. The per-query upper bound of 2 + 4 + 8 + 16 + 5 × 20 = 130
gives at most 65,000 comparisons for 500 questions, below half the
133,692 flat comparisons. Retention and latency at that width are
unknown. Check multi-source wins and the 43 upstream losses first.
