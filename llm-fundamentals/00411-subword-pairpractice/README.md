# F411 · Dividing practice across both writers kept three formats readable

**Passed.** [Plan](../tasks/00399-subword-pairpractice.md)
· [Gates](../tasks/00399-subword-pairpractice.json)
· [Training](../dev/subword_pairpractice.py) · [Assignment](../dev/pairpractice_loss.py)
· [Tests](../dev/test_subword_pairpractice.py) · [CPU audit](../dev/audit411_chain.py)
· Source `5d7b85ac` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00411/001_pairpractice/verified.json)

**Splitting the same number of practice examples between two frozen
writers recovered 185 more original records than practicing with only
the latest one.** The cost on the intermediate archive was four
records. Compared with keeping only the original writer, the main
gain was 17 extra intermediate reads. For a single available snapshot,
keeping the original still looks competitive.

## Half of each batch for each earlier format

Start from [F396 Practice](../00396-subword-stableforecast/README.md)
after its first 12,288 updates. Continue for another 12,288 using
[F403](../00403-subword-generations/README.md)'s exact windows,
replacements, learning rates, fresh optimizer and moving target.
F403's First and Latest are the unchanged comparisons.

The live tree learns to reproduce altered text and predict hidden
neighbors at both 16 and 32 subwords. For the extra reading loss,
take the first eight of 16 shuffled current windows and encode their
64-subword halves with the original F354 writer. Encode the last
eight with the F396 writer. A single decoder reads all 32 roots.
Add 0.25 times their mean token cross entropy to the live loss.
This keeps one practice root per input block and requires two frozen
writers instead of one. Batch sizes and actual compute can differ.
The training uses no archive replay or version labels. Window start
positions differ from F396. Windows can overlap and come from the
same stories.

## Read the same records with the new decoder

Each archive covers the same 2,048 passages. Require every one of
the 64 subwords to match. The original and intermediate roots stay
unchanged. Fresh roots come from the respective updated writers.

| Practice source | Original | Intermediate | Fresh | Previously correct original reads lost |
|---|---:|---:|---:|---:|
| Before this continuation | 1,920 | 1,900 | 1,900 | — |
| Latest | 1,757 | 1,935 | 1,930 | 199 |
| First | 1,946 | 1,914 | 1,949 | 19 |
| Pair | 1,942 | 1,931 | 1,943 | 15 |

| Archive | Pair complete | Correct IDs | Lost / repaired | Pair − Latest, points [95%] | Pair − First, points [95%] |
|---|---:|---:|---:|---:|---:|
| Original | 94.82% | 99.896% | 15 / 37 | +9.03 [7.76, 10.40] | −0.20 [−0.78, 0.39] |
| Intermediate | 94.29% | 99.891% | 25 / 56 | −0.20 [−0.68, 0.34] | +0.83 [0.15, 1.51] |
| Fresh | 94.87% | 99.900% | 31 / 74 | +0.63 [−0.05, 1.32] | −0.29 [−0.88, 0.29] |

Lost and repaired compare with the first continuation. Pair cleared
the 85% floor everywhere. Its gain over Latest on the original
archive exceeded five points with a positive lower bound. It
stayed within two points on the intermediate archive including
the lower bound. Both old archives exceeded their previous exact
rates, satisfying the five-point retention check.

## Did ordering survive?

Each score requires ordering all four pieces on 8,192 open examples.
The gap test hides 16 subwords at every join. Differences use paired
95% intervals in percentage points.

| Pieces | Pair | Pair − before continuation | Pair − Latest | Pair − First |
|---|---:|---:|---:|---:|
| Touching 16 | 67.85% | +4.92 [4.24, 5.59] | +0.17 [−0.04, 0.38] | −0.09 [−0.27, 0.10] |
| Touching 32 | 58.13% | +7.75 [6.93, 8.58] | +0.10 [−0.17, 0.35] | −0.12 [−0.39, 0.16] |
| Gapped 16 | 6.88% | +0.24 [−0.11, 0.60] | −0.02 [−0.15, 0.10] | +0.01 [−0.12, 0.15] |
| Gapped 32 | 10.95% | +0.67 [0.16, 1.20] | −0.18 [−0.35, −0.01] | −0.09 [−0.28, 0.10] |

The touching tasks cleared both accuracy floors, 45% and 40%,
and the five-point retention rule. Gap performance is still weak.
There is a small deficit against Latest on long gapped pieces.

## Limits and checks

The root takes 1,024 bytes versus 112 bytes for packed literal text.
We used a single training stream in one domain, the existing open
panels and two extensions of the same tree. This test starts from
known addresses. It leaves search drift, many generations, changes
of domain and storage of additional writers open. See
[F406](../00406-subword-keydrift/README.md) for a search failure.

Use the F403 archive and dependencies, GPU 0 and a fresh `OUT`.
Run `make test preflight`, check admission, then `make run verify`.
Preflight checked the original and intermediate root bytes, F403's
read statistics, ordering counts and input fingerprints. It checked the batch split, separate loss calculation,
live gradients and fixed writers. Training took 780 seconds on a
3090, with validation token accuracy above 99% at steps 2,048 and
4,096. Training seeds were 4031 and 4032. Paired intervals use
5,000 resamples of records or stories with seeds 4033 and 3592.
Fresh-process evaluation reproduced the saved scores and arrays.

The [first CPU audit](../dev/audit411.py) stopped before the recount.
It expected F373's checksum directly in F411's setup. F411 records
the F396 and F403 checksums instead. The [repaired audit](../dev/audit411_chain.py)
at `6a6cca83` follows both verified parent manifests and requires
their F373 pins to agree. It checked the source hashes, losses,
reads, lost and repaired messages, orders, paired differences and
decision. The original setup, model, training and scores are
unchanged. The closed exam stayed sealed.


**Scope clarification in `exp/00411-r1`.** The earlier preflight
description said “earlier decisions.” Preflight matched F403's read
statistics and ordering counts. The F411 CPU audit checked F411's
decision. The model, results and verdict are unchanged.
