# F442 · Which two past writers should a changing reader practice?

**Bookends passed. First and Rotate also passed. Latest failed.**
[Plan](../tasks/00430-subword-lifespan.md) · [Checks](../tasks/00430-subword-lifespan.json)
· [Interactive charts](/home/user/data/research/llm-fundamentals/exp_00442/001_lifespan/retention.html)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00442/001_lifespan/verified.json)

**Keep the original writer.** After another 18,000 updates,
practicing only the latest format reduced perfect reads of the
original archive from **1,945 to 11 of 2,048**. Practicing only
the first writer finished at **1,948**. Each method used the same
number of current examples, with no training on archived passages.

A second snapshot helped most on the starting model's own
messages. Bookends split practice between the first and
immediately preceding writers. It recovered **37 more G2 messages**
than First at G5, a 1.81 percentage point gain with a paired 95%
interval of +0.98 to +2.64. It recovered eight fewer original G0
messages. First also arranged 24 more short sequences correctly.

Bookends finished six and seven messages behind Rotate on the
two shared intermediate archives, G1 and G2. Both lower bounds
cleared the two-point margin. G1 had received no direct practice
on Bookends in these 18,000 updates. Keeping all earlier writer
snapshots and rotating them through two active slots offered
little advantage on these two archives. This comparison tests
reading at a **known address**. [F457](../00457-subword-reindex/README.md)
separately tests whether the system can find a useful past passage.

## The failure is easy to miss

On Latest, the original archive fell to 785 whole messages after
6,000 updates, 91 after 12,000, and 11 after 18,000. Looking only
at individual subwords would give **98.61%, 95.95% and 93.59%**
correct. At the first failure only 1,820 subwords were wrong
across 131,072 positions. Those errors affected 1,263 different
messages. By the end G1 had fallen to 1,025 exact messages
despite 98.91% of its subwords being correct.

The same final model recovered 1,956 fresh messages and improved
both ordering tests. Current validation never warned us of this
damage. On a separate validation panel all twelve stages cleared
the 90% token stopping threshold at both 2,048 and 4,096 updates.
This does not imply smooth training. For example, at update 512
of Latest's last stage, validation had 98.92% of subwords correct
and only 53.91% of entire messages. The archive tests below run
at stage boundaries only.

## Reads and order at every boundary

G0 through G5 count exact 64-subword reads out of 2,048.
The final two number columns count complete four-piece orders
out of 8,192, using 16 or 32 subwords per piece. A dash means
that writing date has yet to occur.

| Reader | G0 | G1 | G2 | G3 | G4 | G5 | 16 | 32 | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 1945 | 1935 | 1941 | — | — | — | 5559 | 4751 | reference |
| Bookends G3 | 1937 | 1936 | 1952 | 1942 | — | — | 5623 | 4854 | success |
| Bookends G4 | 1927 | 1942 | 1961 | 1958 | 1950 | — | 5709 | 5015 | success |
| Bookends G5 | 1940 | 1930 | 1955 | 1957 | 1965 | 1947 | 5768 | 5085 | success |
| Rotate G3 | 1928 | 1941 | 1958 | 1926 | — | — | 5630 | 4840 | success |
| Rotate G4 | 1928 | 1957 | 1974 | 1958 | 1953 | — | 5715 | 5001 | success |
| Rotate G5 | 1922 | 1936 | 1962 | 1951 | 1960 | 1941 | 5759 | 5070 | success |
| First G3 | 1938 | 1934 | 1944 | 1937 | — | — | 5611 | 4865 | success |
| First G4 | 1950 | 1940 | 1933 | 1942 | 1948 | — | 5718 | 5016 | success |
| First G5 | 1948 | 1923 | 1918 | 1933 | 1942 | 1929 | 5792 | 5094 | success |
| Latest G3 | 785 | 1924 | 1959 | 1932 | — | — | 5610 | 4838 | negative |
| Latest G4 | 91 | 1657 | 1957 | 1953 | 1953 | — | 5711 | 4991 | negative |
| Latest G5 | 11 | 1025 | 1908 | 1953 | 1962 | 1956 | 5766 | 5052 | negative |

## Final difference between Bookends and each control

Percentage points with paired 95% intervals. A positive value
favors Bookends. The primary comparison uses G1 and G2 against
Rotate. Each lower endpoint must reach −2 points.

| Shared test | Rotate | First | Latest |
| --- | ---: | ---: | ---: |
| G0 | +0.88 [+0.29, +1.51] | −0.39 [−0.93, +0.15] | +94.19 [+93.16, +95.17] |
| G1 | −0.29 [−0.88, +0.29] | +0.34 [−0.39, +1.07] | +44.19 [+42.04, +46.39] |
| G2 | −0.34 [−0.98, +0.29] | +1.81 [+0.98, +2.64] | +2.29 [+1.42, +3.17] |
| 16-ID order | +0.11 [−0.09, +0.32] | −0.29 [−0.50, −0.09] | +0.02 [−0.20, +0.24] |
| 32-ID order | +0.18 [−0.07, +0.43] | −0.11 [−0.38, +0.16] | +0.40 [+0.11, +0.71] |

## How many individual answers changed?

Each cell reports lost / repaired at G5 relative to step zero for
G0 through G2 and both order tests. G3 and G4 use their first
read as the reference. A repair means a formerly incorrect
answer is now exact.

| Path | G0 | G1 | G2 | G3 | G4 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bookends | 37 / 32 | 37 / 32 | 23 / 37 | 24 / 39 | 19 / 34 | 254 / 463 | 328 / 662 |
| Rotate | 46 / 23 | 33 / 34 | 22 / 43 | 26 / 51 | 21 / 28 | 255 / 455 | 331 / 650 |
| First | 29 / 32 | 45 / 33 | 56 / 33 | 40 / 36 | 34 / 28 | 238 / 471 | 312 / 655 |
| Latest | 1934 / 0 | 922 / 12 | 76 / 43 | 33 / 54 | 28 / 37 | 264 / 471 | 349 / 650 |

The weakest archive at any boundary also produced the worst
retention change for each method here. Changes are given in
percentage points. The last column reports the lowest token
accuracy across all archives and reading dates.

| Path | Reader / archive | Exact | Worst change and interval | Lowest token accuracy |
| --- | ---: | ---: | ---: | ---: |
| Bookends | G4 / G0 | 94.09% | −0.88 [−1.71, −0.10] | 99.885% |
| Rotate | G5 / G0 | 93.85% | −1.12 [−1.95, −0.34] | 99.878% |
| First | G5 / G2 | 93.65% | −1.12 [−2.05, −0.24] | 99.881% |
| Latest | G5 / G0 | 0.54% | −94.43 [−95.41, −93.41] | 93.587% |

## Decision rule

Use the same known address for a given passage at every date.
An exact read requires all 64 subwords. For the ordering tests
the system arranges four touching pieces by scoring all possible
orders. Require the entire sequence in order.

At each boundary, require at least 85% exact reads on every
available archive, 45% exact order on 16-ID pieces and 40% on
32-ID pieces. In addition, every prior measurement must stay
within five points of its reference, with its lower interval
endpoint strictly above −5. A point failure counts as negative.
If points pass and only an interval misses, the result is
inconclusive. Passing Bookends must also stay within two points
of Rotate on both shared intermediate archives, G1 and G2, at
the final boundary, including both lower endpoints.

Each interval uses 5,000 paired percentile bootstrap draws.
Resample 2,048 passage indices or 8,192 order examples as
appropriate, using seeds 4423 and 4424. Keep the same item
paired across all readers. These are individual 95% intervals
conditional on the training paths and open probes. They exclude
training seed variability. G3 to G5 use identical underlying
texts but each path wrote different messages. Comparing those
dates across paths measures writing and reading jointly.

## What changes from one stage to the next

[F354 Split](../00354-subword-relative/README.md) wrote the
original messages at G0. After 12,288 updates, [F396 Practice](../00396-subword-stableforecast/README.md)
wrote G1. Another 12,288 produced [F411 Pair](../00411-subword-pairpractice/README.md)
at G2. Take that exact checkpoint, including its moving teacher.
Each path adds three stages of 6,000 updates. Write a new archive
at each boundary, G3 to G5. These stages are shorter than the
two preceding ones.

On each assignment two frozen writers each take 16 altered blocks
of 64 subwords. The live decoder recovers all 32 blocks from the
two writers' roots. Add a quarter of the mean cross entropy on this
reading exercise to F411's existing loss. The live tree also copies
the altered text and forecasts neighboring pieces on the original
text at two resolutions, 16 and 32 subwords. Practice uses only the
current batch. The learner receives no archived message or
writing date in the loss.

| Practice rule | For G3 | For G4 | For G5 |
|---|---|---|---|
| First | G0 | G0 | G0 |
| Latest | G2 | G3 | G4 |
| Bookends | G0 and G2 | G0 and G3 | G0 and G4 |
| Rotate | Cycle G0 to G2 | Cycle G0 to G3 | Cycle G0 to G4 |

First and Latest load the same writer into both slots. Rotate
uses one pair for every 100 updates. It visits every pair before
repeating, shuffles pair order, then reverses left and right on
alternate cycles. Each writer receives 64,000 practice blocks in
stage G3, 48,000 in G4 and 38,400 in G5 under Rotate. Bookends
gives 96,000 to each endpoint every stage. G1 never receives
practice on Bookends. G2 receives it only during the first stage.

Reset optimizer moments at each boundary. Use the same AdamW
settings, gradient norm limit of one, 256 warmup steps, peak
learning rate 0.00005 and cosine decay to 0.000005 on every path.
Use no learning from evaluation examples. The closed exam stayed
sealed.

## How new was the training stream?

Every path receives the same 288,000 windows of 128 TinyStories
subwords, 16 windows per update. Draw without reusing any token
position inside this stream or from F354, F396 and F411.
Split into 64-ID halves. Choose eight positions per half and
substitute independent random vocabulary IDs. There were
4,607,523 actual changes in 4,608,000 draws.

The earlier F259 and F314 pretraining runs can share token
positions with this stream. Counts below give how many **new
windows** share a position, share a start offset, or draw from
a story touched by that earlier schedule. Different rows can
count the same window.

| Earlier training | Shared token position | Same start | Shared story |
|---|---:|---:|---:|
| F259 | 167,287 | 1,815 | 216,114 |
| F314 | 106,442 | 673 | 142,514 |
| F354 | 0 | 0 | 19,440 |
| F396 | 0 | 0 | 8,137 |
| F411 | 0 | 0 | 8,474 |

Between the new stages there were also no shared positions.
Among each stage's 96,000 windows, 1,290 in G4 share stories
with G3. In G5, 1,169 share stories with G3 and 1,062 with G4.
Treat a literal double newline as the boundary. Repeated strings
can still occur independently. Seeds were 4421 for starts, 4422
for substitutions, and 44233 through 44235 for writer rotation.

## Replay before training

The original G2 report used a 3090. This comparison uses a 4090.
The saved G0 through G2 roots stay identical. Their readouts can
change slightly between devices. Use the 4090 results at step
zero as the reference throughout.

| Task | Count | F411 on 3090 | Step zero on 4090 | Same verdict | Damaged control |
|---|---:|---:|---:|---:|---:|
| Read G0 | 2,048 | 1,942 | 1,945 | 2,035 | 0 |
| Read G1 | 2,048 | 1,931 | 1,935 | 2,030 | 0 |
| Read G2 | 2,048 | 1,943 | 1,941 | 2,022 | 0 |
| Order four 16-ID pieces | 8,192 | 5,558 | 5,559 | 8,159 | 346 |
| Order four 32-ID pieces | 8,192 | 4,762 | 4,751 | 8,125 | 349 |

Every absolute change was below one percentage point. The same
verdict on a given item held at least 98.73% of the time against
a 98% floor. Shifting root addresses gave zero exact reads against
a 5% ceiling. Shifting order scores between stories gave fewer
than 4.3% correct against a 10% ceiling.

One danger with a captured CUDA training graph is that a nominally
rotating writer might leave its original parameters active. On
two switches the actual practice terms matched independent reads
within 0.000001. Leaving the old selection in place would have
given 4.70638 instead of 4.73467 and 3.19662 instead of 3.16273.
These checks used disposable copies at full peak learning rate.
The study starts from the untouched checkpoint with warmup.

## What needs to be kept?

Each frozen practice writer contains 6,768,384 FP32 parameters,
27,073,536 tensor bytes or 27,087,257 bytes in its saved file.
All paths allocate two practice copies on device, even if both
contain identical weights. These are separate from the live
14,359,936 parameters including its moving teacher.

| Rule | Saved writers needed for G3, G4, G5 | Stored bytes at G5 | Active bytes in practice trees |
|---|---:|---:|---:|
| First | 1, 1, 1 | 27,087,257 | 54,147,072 |
| Latest | 1, 1, 1 | 27,087,257 | 54,147,072 |
| Bookends | 2, 2, 2 | 54,174,514 | 54,147,072 |
| Rotate | 3, 4, 5 | 135,436,285 | 54,147,072 |

This counts the writers needed during a stage. The original
writer must be saved before it changes. The immediately
preceding writer can be taken from the previous live checkpoint.
For the audit we kept all 15 tree files and all twelve new full
checkpoints. Each saved message uses 1,024 bytes for two vectors of
256 FP16 values. Literal storage would take 128 bytes at uint16
or 112 bytes at 14 bits per subword. A successful read only shows
the representation stayed usable. Literal storage remains cheaper
and lossless.

Total disk space for retained practice snapshots was 406,308,855
bytes. Full checkpoints added 689,743,548 bytes. Peak reserved GPU
memory reached 7,671,382,016 bytes. The 72,000 updates across
all four paths took 3,956 seconds including validation. Other
experiments shared this 4090 for part of the run. Timings do
not support a speed comparison between paths.

## Interpretation

[F403](../00403-subword-generations/README.md) saw an earlier
warning when the first writer was replaced. This run started from
the already protected F411 Pair model. It shows that practicing
the first format during the previous change confers little
guarantee once that practice stops. Similarly, the small net loss
of five original reads on Bookends hides 37 losses and 32 repairs.
A system that must recover every detail would need a stronger
guarantee or the original text.

First is a reasonable option when storage permits only one
snapshot. With storage for two, Bookends protected newer messages
better on this stream. Both outcomes may depend on the particular
writer lineage. The control that omits the original used the
latest writer only. A different early checkpoint, a larger
distribution shift or a longer sequence of changes could give
different results.

## Reproduction and checks

Use source `5d47e756`, the fundamentals environment, GPU 1
in PCI order and the verified parent archives for F257, F259,
F314, F348, F354, F359, F371, F373, F396, F403 and F411.
[Inputs](../dev/lifespan_data.py) pins the files and digests.
[Training](../dev/lifespan_train.py) handles the frozen practice
pairs. [Scoring](../dev/lifespan_score.py) computes the changes
and decisions. [Audit](../dev/audit442.py) independently checks
the records. The [local archive](/home/user/data/research/llm-fundamentals/exp_00442/001_lifespan)
contains the schedules, altered draw metadata, model states, loss
traces, saved roots, decoded subwords, order scores and intervals.

From this experiment directory, use an empty output directory
and inspect the setup evidence before running the comparison.
The full development suite passed before and after the run.

```sh
export OUT="$(mktemp -d)"
make test preflight
# Check all seven setup groups and lab admission
make run verify view
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification loaded each checkpoint in a new process and reproduced
all saved predictions, decisions and intervals. The separate CPU
audit covered the training schedules, old and new position overlap,
writer choices at every switch, loss traces, checkpoint identities,
exact reads, order tests and interval decisions. Reproduction checks
the trained checkpoints. It does not constitute another training
seed.
