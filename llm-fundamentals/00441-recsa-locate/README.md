# F441 · A learned locator recovered 25 interrupted pairs net at 4K

**Both gates passed.** [Plan](../tasks/00429-recsa-locate.md) · [Setup](../tasks/00429-recsa-locate.json)
· [Examples](../dev/recsa_mentions.py) · [Training](../dev/recsa_locator.py)
· [Experiment](../dev/recsa_locate.py) · [Tests](../dev/test_recsa_locate.py)
· [Audit](../dev/audit441.py) · Source `123fb676` · `exp/00441`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00441/001_locate/verified.json)

**Context alone located some earlier names.** At 4K it found the
right group in 60/128 interrupted stories and the reader solved
26 pairs. The price was eight fewer correct pairs when the story
stayed together. This barely cleared the 90% retention floor.

## One learned address, one ordinary read

Find repeated capitalized words in F257 training stories. Hide the
central word and mask the detected names around it. Contrast the 24
tokens on each side with the 32 tokens before its later occurrence.
A separate two-block Transformer trained for 8,192 steps on 131,072
examples. On 4,096 subsequent training stories, top-one among 128
in-batch candidates rose from 1.03% to 46.90%, 62.50% and 70.83%
after 512, 2,048 and 8,192 updates. Training took 72 seconds on the
shared 3090. This validation measures matching under the training
task. It does not measure long-distance reading.

At the final query of each [F431](../00431-recsa-distance/README.md)
pair, score eligible mentions 512 or more tokens back. The locator
gets identical inputs for both edits. Open the winner's eight-token
group in each head and layer of the frozen F420 tree. As in
[F438](../00438-recsa-force/README.md) the reader still has to
assign enough attention to use that information. Both edits must
prefer the corresponding answer. No weights update on these pairs.

| Placement | Free | Mean | Weighted counts | Wrong address | Learned | Supplied address |
|---|---:|---:|---:|---:|---:|---:|
| Before, 4K | 81 | 79 | 76 | 77 | 73 | 88 |
| Between, 4K | 1 | 3 | 6 | 0 | 26 | 55 |
| Before, 16K | 77 | 74 | 76 | 75 | 72 | 86 |
| Between, 16K | 1 | 1 | 6 | 0 | 17 | 45 |

Each cell is out of 128. Against free routing the interrupted gains
were +25 [17, 34] and +16 [9, 24], versus counts +20 [12, 29]
and +11 [4, 19]. The intact changes were −8 [−15, −1] and
−5 [−13, 2]. Brackets are 95% paired bootstrap intervals from
5,000 draws, seed 4412. See the scores for every contrast.

| Interrupted | Median candidates | Exact token | Right group | Group in top eight | Won with right group |
|---|---:|---:|---:|---:|---:|
| 4K | 137 | 55 | 60 | 101 | 24 |
| 16K | 637 | 39 | 42 | 76 | 16 |

The reader used only the highest-ranked address. Merely expanding
the beam would not guarantee better answers. In particular it already
failed on 36/60 and 26/42 correct addresses. A future gate should
also avoid forcing an unrelated group when the relevant fact is recent.

## Limits and checks

The detector is specific to single-token capitalized words. We relaxed
its frequency filter after an input coverage check revealed nine missed
answer IDs. These are open development pairs. Reading the question at a
known time, large artificial interruptions and a full dot-product scan
make this a diagnostic. Repeating the scan for every token would incur
quadratic cost. [F444](../00444-recsa-index/README.md) tests a tree.

Use the [Makefile](Makefile) on GPU 0 with F438 inputs, F146 CACHE and a
fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. All seven setup checks passed. Fresh-process replay
from checkpoints matched validation, scores and paths exactly. An
independent CPU audit checked training eligibility, rankings, openings
and decisions. Both development suites passed. No retraining replication.
