# F522 · Reranking helped even when the correction saw another question

**Negative on the joint-reading test.**
[Plan](../tasks/00510-recsa-rerank.md) · [Checks](../tasks/00510-recsa-rerank.json)
· [Lists](../dev/recsa_jointdata.py) · [Model](../dev/recsa_joint.py)
· [Runner](../dev/recsa_rerank.py) · [Tests](../dev/test_recsa_rerank.py)
· [CPU audit](../dev/audit522.py) · Source `82a51437` · Tag `exp/00522`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00522/001_rerank/verified.json)

**On 384 interrupted stories the corrected ordering found the
right group 150 times, up from 126. Giving the correction a
different question still found it 148 times.** The original
locator continued to see the right question in every condition.
The gain is useful evidence for reranking. The contribution of
matching the two contexts again remains uncertain.

## A correction after retrieval

Take the top eight earlier mentions from the [F520](../00520-recsa-mining/README.md)
Hard and Base locators on [F452](../00452-recsa-unseen/README.md).
Group uses a content tree with beam eight. Scan exhaustively
scores eligible mentions. Every list stays fixed, even when all
eight candidates miss the correct group. Mask all detected names
and omit the central word. Keep the original candidate cosine
divided by .07 as the starting score.

Joint reads the 48 earlier and 32 recent subwords together with
two attention blocks initialized from Hard. Add a learned scalar
per proposal. Displaced uses the same model and original scores,
but swaps the 32 recent subwords for this extra read. Exchange
questions in pairs within the three original story groups.
Neither correction sees the address label, edit or break
location. A hit means the first proposal belongs to the cue's
aligned group of eight. Exact scores the individual position.

| Proposals | Absent | Original hits | Joint hits | Displaced hits | Recovered / lost | Joint exact | Joint hits on oracle wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard Group | 185 | 126 | 150 | 148 | 30 / 6 | 126 | 120 |
| Hard Scan | 117 | 157 | 192 | 188 | 45 / 10 | 166 | 155 |
| Base Group | 211 | 112 | 127 | 129 | 25 / 10 | 103 | 102 |
| Base Scan | 157 | 132 | 164 | 163 | 44 / 12 | 142 | 132 |

Recovered and lost compare Joint to Original on the same stories.
The last column counts overlap with the 297 cases solved by
[F514](../00514-recsa-confirmage/README.md) when given the true
address. No new reader predictions were made. Every list missing
the address counts as a miss. On Hard Group a further 49 lists
contained the answer and Joint still chose a wrong group.

| Change in group hits | Joint vs original | Joint vs displaced |
|---|---:|---:|
| Hard Group, primary | +24 [13, 35] | +2 [−4, 8] |
| Hard Scan | +35 [21, 50] | +4 [−3, 11] |
| Base Group | +15 [3, 27] | −2 [−8, 4] |
| Base Scan | +32 [18, 47] | +1 [−6, 8] |

The primary gain cleared the ten-hit test over original ordering.
It missed both the five-hit floor and positive lower bound against
displaced questions. Intervals are paired 95% percentile bounds
over 5,000 draws of the 192 intact exchange pairs, seed 5222.

## Training and verification

Use 65,536 new positive examples and 4,096 subsequent examples
for validation. The mentions span F257 training offsets
135,000,454–192,265,087. For each batch of 32, sample 512
other eligible mentions, score with Hard and take the best seven
per query. Add the positive at a random position. The 725,204
eligible training competitors came from [310M, 328M), and 80,481
validation competitors came from [328M, 330M). These regions
are separate from F520 training and the inserted passages.

Train 471,809 parameters with frozen word embeddings, seed 5221.
The correction starts at zero. Validation on forced-present lists
selected the second epoch by lowest cross entropy before testing.

| Updates | Validation nats | Top one |
|---:|---:|---:|
| 0 | 1.3942 | 63.57% |
| 512 | 1.3110 | 64.48% |
| 2,048 | 1.2548 | 65.11% |
| 4,096 | 1.2341 | 65.65% |

Training took about 21 seconds on a 3090 after list construction.
Reranking adds eight 80-position sequences per question. Across
two layers and two heads this represents 204,800 attention scores
per question, plus projections, value mixing and feed-forward
work. It requires access to each earlier masked passage.

One explanation is that the model learned what a passage likely
to introduce a recurring name looks like. Training selected
recurring positives alongside arbitrary eligible mentions.
A key-only correction would test how much of this gain can be
computed when writing a memory. A single displacement control
cannot show that the question contributes nothing. These are
reused development stories, one seed and a known question time.

Use the [Makefile](Makefile) with GPU 0, F146 CACHE and the listed
archives. Set a fresh OUT and run `make test preflight`, inspect
and admit, then `make run verify`. All setup checks passed, including
the masked views under both edits and changed hidden answers.
Fresh replay matched lists, validation from all checkpoints,
rankings and scores exactly. The CPU audit checked the sources,
every top-seven selection, checkpoint choice, controls and results.
Both development test suites passed.
