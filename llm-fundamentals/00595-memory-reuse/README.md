# F595 · Saving a conclusion for a later question

**Passed the planned reuse test.** [Change a fact in the recorded scenes](/home/user/data/research/2026-12-31-frozen/cities.html)
· [Plan](../tasks/00583-memory-reuse.md) · [Pilot](../tasks/00583-memory-reuse.json)
· [Results](/home/user/data/research/llm-fundamentals/exp_00595/001_reuse/results.json)
· [Independent audit](../dev/memory_reuse_audit.py) · [Replay](/home/user/data/research/llm-fundamentals/exp_00595/001_reuse/verify.log)

A saved conclusion solved 249/512 location groups versus 83 with one read of the original facts. Direct color matching solved 364.
The continuous result and the highest-token result were close.
Only 35 of 128 scenes survived every change in both orders.

## What happened in one stream

1. The pen is in the pink box. The cup is in the black box.
2. The black box is with Max. The pink box is with Grace.
3. Save the answer to “Who has the pen?” and the equivalent
   answer for the cup. No locations or eventual question exist yet.
4. Later, Max is in London and Grace is in Paris. Where is the pen?

This is an illustration. The viewer shows literal cases. F594's
frozen lexical selector first wrote two independent records, each
with four content vectors. Qwen visited each object slot in order.
For each it wrote the mean input embedding weighted by its full
next-token probabilities. The conclusion contains just those two
vectors and their corresponding object vectors. The discrete
control takes the highest-logit token. Neither uses a list of
candidate owners. Subsequent calls read the same saved conclusion
and a new observation. They do not reopen A or B or use an old
attention cache. Each call has a single context.

We supplied the questions for the sweep, the boundaries, the
new observation as text and the grammatical frame “__ has the __.”
The experiment teaches no new weights. It probes storage and
reuse of a derived relationship with known addresses. The syntax,
reader and available objects are tightly constrained.

## Changing all three inputs

For each of 128 scenes, cross the orders of B and C, then change
which object goes in which box, which owner has which box, and
which city belongs to which owner. Ask about both objects. A group
requires 16 answers for one pair of orders. A scene requires all
64. Opposite order puts the colors in B in the reverse order from
A. A correct row must strictly prefer the right city to the other.
Free is the first token over the entire vocabulary. A tie can
fail the strict test and still win the unrestricted argmax.

| Evidence given to the reader | Rows / 8,192 | Free | Groups / 512 | Opposite / 256 | Scenes / 128 | Read positions |
|---|---:|---:|---:|---:|---:|---:|
| All three in English | 6,374 | 6,405 | 83 | 1 | 0 | 60 |
| Compact A and B, then C | 5,839 | 5,883 | 6 | 0 | 0 | 46 |
| Saved continuous owner | 7,427 | 7,434 | 249 | 91 | 35 | 40 |
| Saved highest token | 7,406 | 7,414 | 245 | 89 | 35 | 40 |
| Match same positions | 4,083 | 4,096 | 182 | 0 | 0 | 40 |
| Match color by cosine | 8,010 | 8,020 | 364 | 182 | 73 | 40 |
| Correct owner supplied | 8,010 | 8,020 | 364 | 182 | 73 | 40 |
| Fix A, B or C separately | 4,086 / 4,082 / 4,084 | 4,096 / 4,094 / 4,094 | 0 each | 0 each | 0 each | 40 |

The continuous gain in complete groups over all three English
records was 32.42 percentage points (paired 95% interval 25.39 to
39.84). Against the position rule it was 13.09 (8.01 to 18.16).
Against the highest token it was 0.78 (−0.59 to 2.54). Each fixed
assignment cost 48.63 points (42.38 to 55.08). The cosine join
beat the continuous conclusion by 22.46 (16.99 to 28.13).
Bootstrap all four order combinations together within a scene.

The cosine rule compares the supplied color slots and copies the
corresponding owner. It uses a 16-name dictionary to convert the
leading space for the start of a sentence. The same-position rule
uses the same dictionary. Cosine found the correct alignment in
all 1,024 records. Its predictions matched the supplied answer
control on every row, although 86 logit records differed.

## Which stage failed?

[Recount the errors](../dev/memory_failure.py). Of 2,048 first-stage
predictions, 1,881 picked the correct unrestricted token. These
included 996/1,024 with matching color order and 885/1,024 with
opposite order. Both names were right for 857 of 1,024 records.

| Correct first-stage tokens | Rows | Continuous correct | Highest token correct |
|---|---:|---:|---:|
| Both | 6,856 | 6,709 | 6,709 |
| Only the one asked about | 668 | 648 | 650 |
| Only the other one | 668 | 70 | 47 |

The last row accounts for 598 of the 765 continuous errors. The
soft message recovered 41 answers the discrete version missed
and lost 20 it got right. The conclusion can propagate an earlier
mistake. These conditional counts describe where the errors occur.
They do not show how editing the stored representation would
change those same cases.

## Matched reasoning check

[Supplementary plan](MATCHED.md) · [Implementation](../dev/memory_matched.py)
· [Matched results](/home/user/data/research/llm-fundamentals/exp_00595/001_reuse/matched/results.json)

After seeing the one-call result we held the two intermediate
questions fixed and gave them A and B in original English. Keep
the same object slots, continuation and final city question.
The pilot passed with 462/512 owner preferences. With the continuous
write, original English got 7,534 rows, 273 groups, 96 opposite
groups and 39 complete scenes. With the highest token the totals
were 7,539, 270, 95 and 39. The continuous gain over one English
read was 37.11 points (30.86 to 43.36). The observed gain over
two calls using compact inputs was 4.69 points (−1.76 to 10.94).
The latter difference is uncertain. The strongest evidence favors
splitting the task into steps. Both routes used a scripted sweep.

The supplementary sweep needed two calls of 51 positions and
5.91 seconds for the same 1,024 records. It used revision
`3765b35f`. The offline viewer shows the original ten arms.

## Qualification, cost and reproduction

The first isolated A probe asked for the color of a “box” absent
from the compact string. It missed the 85% pilot threshold with
416/512 on the 3090. A [case-insensitive recount](../dev/memory_color_probe.py)
also got 416. Asking which color is paired with an object got
484 there and 488 on the 4090. We retained the first probe and
documented this change before admission. The 4090 test got
1,772/2,048 and 1,972/2,048 respectively. B alone got 2,032/2,048,
C alone 1,024/1,024 and true owner slots 2,048/2,048.

On 32 pilot scenes the plain English scaffold with correct slots
solved 94/128 groups, the colon scaffold 16. Explicitly instructing
the reader to look up the owner first yielded zero groups under
both. Use this pilot to select a frame. Do not extrapolate from
one prompt to arbitrary model reasoning.

The set of 1,024 records took 1.16 s for the initial writer
including setup and 4.90 s for the two 37-position owner calls
per record. The subsequent 8,192 reads took 19.29 s with stored
slots, compared with 26.32 s for English in one pass. These are
batched costs on a 4090 with repeated questions. The position count
for R reads is 74 + 40R positions versus 60R, fewer at R ≥ 4,
before accounting for the selector. The complete run peaked at
10.47 GB allocated. Four BF16 vectors cost 16,384 bytes. With a
known tokenizer, four 32-bit token indices cost just 16 bytes.
The mixture has no clear advantage at that storage price.

[Source generation](../dev/memory_cities.py) · [Writer](../dev/memory_conclusion.py)
· [Reader](../dev/memory_reuse.py) · [Run directory](/home/user/data/research/llm-fundamentals/exp_00595/001_reuse/)
· Main revision `fa8b1bd0` · Tag `exp/00595`.
F590 environment, F594 Lexical weights `ddfc4d4a`, seed 595,
no closed exam. Replay checks the exact archived tensor hash,
every answer, the held records and interval calculations.
The CPU audit reads the English independently. Offline Chromium
checks covered all 81,920 displayed answers and 5,120 groups.

```sh
export OUT=$(mktemp -d)
make test pilot
make run verify audit
make match rematch check-match
# On the canonical DATA directories, build the linked views
make page
```
