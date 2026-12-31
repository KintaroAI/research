# F520 · A more plausible competing mention helped exhaustive retrieval

**Primary test passed. The tree gain remains uncertain.**
[Plan](../tasks/00508-recsa-mining.md) · [Checks](../tasks/00508-recsa-mining.json)
· [Training](../dev/recsa_distractors.py) · [Ranking](../dev/recsa_hitcheck.py)
· [Run](../dev/recsa_mining.py) · [Tests](../dev/test_recsa_mining.py)
· [CPU audit](../dev/audit520.py) · Source `ebd02de1` · Tag `exp/00520`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00520/001_mining/verified.json)

**The locator found the right group in 157 of 384 interrupted
stories, up from 132 before further training and 137 with the same
training on random competitors.** It used the same 245,130 remote
comparisons in every scan. The cheaper content tree reached 126,
up from 112. Both methods still missed most stories.

## What changed during training

Continue the [F441](../00441-recsa-locate/README.md) two-block
Transformer from step 8,192. Show the 24 subwords on each side
of an earlier mention and the 32 just before a later one. Omit
the earlier word and mask all detected names in both views. For
each query keep the usual 128 keys and append one extra competitor
to the query-to-key loss. Leave the reverse loss unchanged.

Random takes a uniform extra key. Hard takes the strongest match
by the frozen starting model. Both draw from the same 512 distinct
mentions sampled per batch. The updated locator encodes the chosen
key again. Use the same order of 131,072 positive examples over
two more epochs, 2,048 fresh AdamW updates and a frozen word table.
The plan specifies the schedule, seed and stopping gates.

| Training | Mean initial cosine of extra key | Same spelling /262,144 | Validation at 512 | At 2,048 |
|---|---:|---:|---:|---:|
| Random | .0083 | 28,675 | 69.87% | 71.22% |
| Hard | .5438 | 58,213 | 68.97% | 70.17% |

The initial validation was 70.83% on 4,096 subsequent training
stories with 128 choices. That small task favored Random at the
end. The long test gave the opposite ranking. Hard more than
doubled the number of same-spelling negatives. These can carry
valid associations or describe different people. No spelling
filter was used.

Mining once required 399,809 key and 131,072 query embeddings plus
134,217,728 dot products. This took about two seconds on a 3090.
The matched runs took about 18 and 19 seconds. An ordinary random
sampler could skip the mining cost. These timings describe this run.

## Retrieval over 16K subwords

Use all [F452](../00452-recsa-unseen/README.md) interrupted stories.
A hit means the top proposal is in the cue's aligned group of eight.
Exact requires its individual position. Top eight asks whether any
of eight proposals hit. Split top-one errors by where the proposed
mention occurred. The original prefix can include unrelated text.

| Search and training | Hits | Exact | Top eight | Hits solved by oracle | Top eight solved by oracle | Errors in insert | Other errors | Comparisons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scan, Base | 132 | 116 | 227 | 103 | 176 | 189 | 63 | 245,130 |
| Scan, Random | 137 | 123 | 237 | 109 | 182 | 183 | 64 | 245,130 |
| Scan, Hard | 157 | 140 | 267 | 127 | 207 | 169 | 58 | 245,130 |
| Group, Base | 112 | 88 | 173 | 88 | 132 | 211 | 61 | 46,194 |
| Group, Random | 110 | 95 | 180 | 83 | 135 | 221 | 53 | 46,177 |
| Group, Hard | 126 | 107 | 199 | 98 | 152 | 202 | 56 | 46,157 |

Scan gained 25 [16, 35] over Base and 20 [12, 29] over Random,
clearing both twelve-hit and positive-bound tests. Brackets are
95% paired percentile intervals over stories, 5,000 draws, seed
5202. [Group](../00444-recsa-index/README.md) used beam eight and
gained 14 [−2, 30] and 16 [0, 32]. Tree comparison counts vary
slightly with the occupied branches. They exclude embedding and
building the index.

With the true address supplied at virtual age 128, the frozen
[F514](../00514-recsa-confirmage/README.md) reader solved 297
pairs. The two oracle columns count intersections with that set.
[F516](../00516-recsa-transferage/README.md) ran the actual reader
on Base. No new reader answers were evaluated here. Reranking the
eight Hard tree proposals could at most recover another 73 hits.
In 185 cases none of the eight reached the right group.

## Checks and limits

Verified F257 training offsets before mining. The F441 training
and validation mentions spanned 15,001,379–126,648,687. All
competitors and their contexts lay in [300M, 310M), with centers
300,000,036–309,999,904. The inserted passages used [360,000,000,
365,898,240). Open source stories used shards 24–29, separate
from the training shards used (02–23) and report shard 49.
These checks establish source separation for training the locator.
The frozen text embeddings were pretrained on this corpus, and
similar stories could recur. This is one training seed on reused
development stories with known question times and detected names.

Both edits and changes to hidden answers gave identical masked
views in all 384 cases. Every true cue was eligible. Qualification
reproduced F441 validation and all F452 embeddings, scores and
winners. Both single-step loss checks passed with frozen tables.

Use the [Makefile](Makefile) with GPU 0, the F146 cache and the
listed archives. Set a fresh OUT and run `make test preflight`,
inspect and admit, then `make run verify`. Fresh checkpoint replay
matched mining, validation, embeddings, rankings and scores exactly.
The CPU audit checked support, choices, training logs, traversal
and all paired decisions. It did not retrain the models.
Both development test suites passed.
