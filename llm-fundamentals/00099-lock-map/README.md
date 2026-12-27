# F00099 · Can a learned spelling change be fixed in place?

**Complete · 27 December 2026** · Source `exp/00099` (`9a375d0d`) · [Plan](../tasks/00087-lock-map.md) · [Training](../dev/lock_map.py) · [Reproduce](Makefile)

**The map locked the correct spelling in all six cases.** Replacing the continuous map
with 27 indices saved 0.05402–0.05691 bits per character on the four exchanged-letter
tests. Adding 3,072 private weights matched the full copy within the acquisition limits
on all four. On ordinary stories only Full qualified. On the first return to familiar
stories after either exchange, both the small adapted branch and Full paid more than
the 0.03 access limit on average.

[Explore every checkpoint and passage](/home/user/data/research/llm-fundamentals/exp_00099/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00099/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00099/audit.json)

## What the learner knows

The [F64](../00064-local-split/README.md) Winner pair from seed 2701 learned Shakespeare then GPT-4
stories (SG), or the reverse (GS). Supply the fork and assign all new GPT-3.5 story
excerpts H to the story specialist’s branch. Freeze both originals and their AdamW
states. Each excerpt contains one initial character and 128 targets from one story.
Use separate stories for 512 incoming excerpts, 512 held-out excerpts and 32 first
returns to GPT-4 stories G. TinyStories data03 rows 35000–49999 supply the three
pools. The [plan](../tasks/00087-lock-map.md) gives exact offsets and seeds. One
exchange changes 6,797 incoming targets (i/o), the other 5,523 (r/s). Change spelling
on inputs and targets together. Keep the old probes and returns unchanged.

Start with [F97](../00097-branch-size/README.md)'s 27 × 27 identity map over space
and lowercase letters. Both input and output use the same transformed embedding rows.
Keep all 256 logits. Frozen uses the story specialist unchanged. Exact supplies the
right permutation at the beginning. These are controls. Continuous trains the map and
Full updates all weights. Both try two fresh AdamW rates through 128 updates. Select
by incoming loss before updates, using the lower rate in a tie. Cumulative loss
includes the selected prefix retrospectively. No test or return score informs learning.

At 128, 144 and 160 read the largest coefficient in each row. Accept only when all three readings
give the same permutation. Reject identity if the map saves more than 0.03 bits per character
over Frozen on excerpts 97–160. A rejected lock would keep learning the continuous map.
Lock keeps only the 27 chosen indices. Lock + vectors also trains the 3,072 biases and
normalization weights at 0.003 for the remaining 352 excerpts. Neither revises a locked
permutation.

## What did translation solve?

Each cell shows **cumulative incoming / held-out** loss in bits per character after 512
excerpts. Lower is better. A learned branch must trail Full by at most 0.03 on each
measure and stay within 0.03 of Frozen on the four old routed probes. Full beat Frozen
by more than 0.03 on the held-out test in all six cases. Bold marks the smallest
qualifying branch for each case.

| Order and text | Frozen | Exact | Continuous | Lock | Lock + vectors | Full |
|---|---|---|---|---|---|---|
| SG plain | 2.11540 / 2.12410 | 2.11540 / 2.12410 | 2.16783 / 2.18268 | 2.13378 / 2.12410 | 2.11398 / 2.08104 | **2.04961 / 2.04025** |
| GS plain | 2.10233 / 2.10883 | 2.10233 / 2.10883 | 2.15238 / 2.16150 | 2.11959 / 2.10883 | 2.10516 / 2.07962 | **2.04595 / 2.02915** |
| SG i↔o | 3.10295 / 3.12949 | 2.11540 / 2.12410 | 2.25102 / 2.17916 | **2.21163 / 2.12410** | 2.19183 / 2.08104 | 2.27322 / 2.16161 |
| GS i↔o | 2.99687 / 3.02372 | 2.10233 / 2.10883 | 2.20382 / 2.16510 | 2.16517 / 2.10883 | **2.15074 / 2.07962** | 2.22183 / 2.07024 |
| SG r↔s | 3.07740 / 3.04740 | 2.11540 / 2.12410 | 2.23846 / 2.18100 | **2.20180 / 2.12410** | 2.18200 / 2.08104 | 2.26246 / 2.12651 |
| GS r↔s | 2.98603 / 2.96198 | 2.10233 / 2.10883 | 2.21019 / 2.16286 | 2.17395 / 2.10883 | **2.15952 / 2.07962** | 2.21539 / 2.07121 |

**Projection passed.** No lock abstained or chose the wrong permutation. Exact reproduced
plain Frozen on every training and test target within 0.000002 bits. Lock reached the
same held-out loss at 160, paying for discovery in the incoming score. Even on plain H,
locking identity removed a continuous-map penalty of 0.05858 in SG and 0.05267 in GS
at 512. The benefit of locking can include undoing unhelpful changes to other letters.
Continuous itself qualified on just one exchange, SG i/o.

**Separate domain benefit missed the planned margin.** The vectors improved held-out
loss by 0.04306 in SG and 0.02921 in GS. The plan required more than 0.03 in both.
Within each order the improvement matched plain H within 0.000001 for both exchanges.
Once translated, the same suffix teaches the same ordinary stories. These are paired
controls on one seed.

That small GS benefit still changed the capacity decision. Lock alone trailed Full by
0.03859 on i/o and 0.03763 on r/s in GS. With vectors the gaps fell to 0.00938 and
0.00841. Lock + vectors was the smallest option to qualify in both orders for either
exchange. Its own held-out scores were almost identical on plain text, where Full could
spend all 512 excerpts on ordinary adaptation and won by 0.04079 and 0.05047. Relative
success on exchanges depends on the difficulty facing the full copy too.

## Can the system use the old skill immediately?

The readout gives ¼ of its initial probability to the story specialist, ½ to the other
original and ¼ to the branch. A switch has probability 1/256 per target, split equally
between alternatives. Frozen duplicates the specialist in the third slot. Only past
targets inform the next vote. On the four old probes, each restarted at this prior,
the largest increase over Frozen at 512 was 0.00416. Frozen originals already made the
same long probes easy in [F97](../00097-branch-size/README.md#retention-and-access).

Start each first G excerpt separately from the probabilities carried through H.
Score 128 targets before any return practice. Cells give the **mean routed increase
over Frozen (number above 0.03 out of 32)**. Exact and Lock agree to the displayed
precision. The 32 passages are shared across all cases.

| Order and text | Continuous | Lock | Lock + vectors | Full |
|---|---|---|---|---|
| SG plain | +0.00210 (0) | 0.00000 (0) | −0.00078 (0) | −0.01326 (0) |
| GS plain | −0.00135 (0) | 0.00000 (0) | −0.00183 (0) | −0.01420 (4) |
| SG i↔o | +0.02034 (0) | +0.03819 (26) | +0.03695 (26) | +0.03578 (24) |
| GS i↔o | +0.00892 (0) | +0.03544 (28) | +0.03543 (28) | +0.03683 (28) |
| SG r↔s | +0.02739 (3) | +0.04454 (32) | +0.04236 (30) | +0.04101 (27) |
| GS r↔s | +0.03133 (24) | +0.04290 (30) | +0.04190 (30) | +0.03991 (27) |

Lock, Lock + vectors and Full each exceeded the mean access limit in **all four**
exchange cases. The adapted branch entered these returns with 95.8–98.0% of
the vote. The old specialist remained unchanged. Continuous made fewer costly returns
but also learned the new text less well. For example, on GS i/o it entered with 32.3%
of the vote and trailed Full on the new test by 0.09485. Comparing return losses
alone would reward the weaker branch on this switch.

## Cost and checks

| Branch | Final private bytes | AdamW bytes | Updates including rate trial | Median seconds |
|---|---:|---:|---:|---:|
| Continuous | 2,916 | 5,836 | 640 | 5.92 |
| Lock | 27 | 0 | 288 | 2.72 |
| Lock + vectors | 12,315 | 24,648 | 640 | 5.94 |
| Full | 2,248,704 | 4,497,536 | 640 | 7.09 |

Each lock first trains the 729-weight map. Either rate trial uses 2,916 weight bytes
plus 5,836 AdamW bytes. The stored permutation uses one byte per row. Vectors take
another 12,288 weight bytes. These are private tensor payloads over the shared parent.
The harness materializes full working copies. The six archives containing checkpoint
snapshots and traces together occupy 130,737,212 bytes.

All learned options score one branch and two originals per incoming target, plus a
second rate trial over 16,384 targets. The harness shares original forecasts and the
map prefix. Median times include the shared prefix for each lock and exclude original
forecasts and probe scoring. Lock batches inference after 160. The whole comparison
took 182.8 seconds on an RTX 4090. The map selected 0.01 throughout, Full selected
0.0001 on plain H and 0.0003 on both exchanges.

From this directory use `make test run verify page OUT=/tmp/F99-copy` with an empty
destination, the topic environment, GPU 1 and the F64 archive. The run used a
hash-checked local cache of the F64 inputs via `BASE=/tmp/f96seed`. The plan was
committed at `22899869`. The training file's SHA-256 matches commit `3b3baa51`.

All five [targeted tests](../dev/test_lock_map.py) passed before and after training.
The [separate verifier](../dev/verify_lock_map.py) checked the input hashes against an
independent draw, reconstructed the tied models, rescored the open probes and all 1,152
branch and passage combinations, and recomputed the decisions. It used an explicit
three-state transition and direct log probabilities. It checked pre-update trace entries
at saved checkpoints and rate selection against both prefixes. It did not repeat
optimization. The [offline viewer](../dev/lock_map_page.py) reproduced all eight
checkpoint readings and every routed return across all conditions at three browser
widths. The splits passed 128-character overlap checks and the closed exam stayed sealed.

## Next

Keep Lock + vectors as a small reference for these two exchanges under supplied
assignments. Test whether a router can shift back sooner on short visits while
preserving the new-story gains. Compare forecasts with the same trained models and
histories, including the cost of using the old specialist too early. Learned training
assignments, rarer letters and non-permutation changes remain open.
