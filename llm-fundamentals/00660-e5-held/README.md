# F660 · Four continuous slots failed on new pairings of familiar people

[Plan](../tasks/00648-e5-held.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00660/001_held/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative.** The four-color projection solved 13/32 practiced pairs
and unused colors at 2,048 updates. When the same people were paired
differently, it solved **0/232**. Text solved all 232. All four frozen
checkpoints failed every new-pair panel even on the four colors used
to teach the varied model. The earlier improvement on practiced
pairs did not establish that the slots learned who gave what to whom.

## Same projection, new partners

Take all 66 unordered pairs of the 12 people who appeared in the eight
practiced transfers. Preserve both orders, both verbs, both questions
and all eight colors. A complete panel requires eight correct answers
for one pair and color. Ties fail. Use the original supplied addresses,
E5 inputs and frozen Qwen2.5-3B-Instruct. The four-slot projection was
trained on red alone or on four colors in [F646](../00646-e5-acquire/README.md)
and [F648](../00648-e5-colors/README.md), continued in
[F654](../00654-e5-persist/README.md). No updates here.

Cells show **answers / complete panels**. The first four colors are
red, blue, green and yellow. The other four are white, black, orange
and pink. The last two rows partition the new-pair unused-color test.

| Pairs and colors | Possible | Red 1,024 | Varied 1,024 | Red 2,048 | Varied 2,048 | Nearest practiced text, Varied |
|---|---:|---:|---:|---:|---:|---:|
| Practiced, first four | 256 / 32 | 140 / 6 | 197 / 15 | 148 / 8 | 246 / 28 | 256 / 32 |
| Practiced, other four | 256 / 32 | 99 / 0 | 153 / 5 | 104 / 0 | 199 / 13 | 236 / 24 |
| New, first four | 1,856 / 232 | 141 / 0 | 408 / 0 | 150 / 0 | 341 / 0 | 685 / 0 |
| New, other four | 1,856 / 232 | 119 / 0 | 410 / 0 | 131 / 0 | 367 / 0 | 633 / 0 |
| Within normalization | 1,184 / 148 | 88 / 0 | 260 / 0 | 77 / 0 | 254 / 0 | 409 / 0 |
| Outside normalization | 672 / 84 | 31 / 0 | 150 / 0 | 54 / 0 | 113 / 0 | 224 / 0 |

The primary test required more than half the individual answers and
at least 29 additional complete panels over Red, with gains on pairs
outside input normalization and robustness to omitting each person.
Only the individual advantage over Red passed. Nearest text copies
both answers from one previously trained event chosen by cosine.
An unpracticed pair cannot have both names in that source. A complete
new-pair panel is therefore impossible for this shortcut.

## What went wrong?

On the new-pair unused-color grid the 2,048-step Varied projection
got 367/1,856 answers right. It named the wrong actor in the event
333 times, a prior partner outside the event 208 times, gave 884 other
responses and tied 64 times. Repeating the first order scored 364,
and reversing the order scored 333. Both roles were correct on just
6/928 events. The first and second role totals were 137 and 230 of
928. The two verbs scored 197 and 170. Switching verbs while holding
the question and name order fixed gave only nine fully correct pairs.

On all 58 new pairs, the Varied answer counts per color out of 464
went from 97, 94, 107, 110, 104, 97, 98, 111 at 1,024 to
82, 87, 87, 85, 89, 86, 90, 102 at 2,048. All declined while practiced
pairs improved. This one trajectory cannot establish a general law of
forgetting. Varying the **partners** during training is a separate test.

## Checks, cost and scope

All 2,688 normalization inputs matched bit for bit. The 37 new
pairs within that bank had contributed to normalization. Another
21 did not. Earlier open evaluations had seen 52 pilot and 196 test
events. Only the projection-update pairing is novel. The twelve
people had unequal exposure. The results cover a single schedule,
limited grammar and supplied event addresses. The explicit name
readout in [F656](../00656-e5-mixed/README.md) had different supervision,
capacity and training data. Its results are not a matched comparison.

The gate reproduced the two highest logits and IDs on 512 requests at
each checkpoint. Embedded text matched direct text on 4,224 prompts.
All 3,712 new-pair text answers were correct, empty and opposite text
each scored zero. An independent CPU audit checked the archive,
eligibility, prompts, ties, shortcuts, counts and criteria. Test calls
used 439,296 projected positions, with 122,496 for text and 122,496
for the embedded check. The four test passes took 16.46–16.77 s each,
plus 2.30 s for the bank and 44.54 s for admission. Peak test allocation
was 6.43 GB on one RTX 3090. See audit.json for costs, every actor
and paired checkpoint outcome.

Use the pinned reader and E5 assets and original runs specified by the
[Makefile](Makefile). Run from this directory on a fresh path.

```sh
make setup bank check OUT=/tmp/held-new
make test audit OUT=/tmp/held-new
```
