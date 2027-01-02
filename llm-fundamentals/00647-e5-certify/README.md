# F647 · The 81-token list was unnecessary, but transfer depended on the names

[Plan](../tasks/00635-e5-certify.md) · [Predictions and checks](/home/user/data/research/llm-fundamentals/exp_00647/001_certify/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Retention and acquisition passed. One of two new combinations passed.**
Searching all ordinary Qwen inputs chose exactly the same token at all
11,520 predicted positions as the 81-word training pool. It preserved
118/118 earlier successes and solved 84 complete New panels. But
when new names appeared with old verbs, it solved just 11/128.

## Remove the word list

Use the same [protected projection](../00637-e5-moments/README.md)
as [F638](../00638-e5-lexical/README.md). It gets a single E5-base-v2
record at a supplied address. It predicts the two names, verb, color
and preposition in an eight-token sentence. The three fixed positions
are supplied. Replace each prediction with the closest frozen Qwen
input embedding by cosine, before appending either ownership question.
Qwen2.5-3B-Instruct can answer with any output token. Ties count as
errors. No weights changed here.

Each condition has 384 distinct events and 1,024 requests. A panel
requires eight correct answers covering both verbs, actor orders and
ownership questions. The original training phase used one cast with
“gave” or “received”. The second phase used a new cast with “handed”
or “took”. All the words are familiar. The last two rows mix phases.

| Names and verbs | Full vocabulary answers /1,024 | Panels /128 | Continuous panels | Text panels | Swap panels |
|---|---:|---:|---:|---:|---:|
| Old names and verbs | 1,015 | 119 | 112 | 119 | 3 |
| New names and verbs | 955 | 84 | 46 | 120 | 3 |
| Old names, new verbs | 982 | 99 | 72 | 127 | 3 |
| New names, old verbs | 730 | 11 | 1 | 119 | 0 |

**Controls.** Continuous sends the same five predicted vectors directly
to Qwen. Swap takes both actor slots from the record 192 places away.
Some name pairs survive this displacement, including 10/384 with new
names and old verbs. Forcing one order or choosing an unrelated address
gave zero panels in every raw condition.

On New, the full search solved 38 more panels than Continuous. The
paired interval was +16.94 to +44.00 percentage points. Against Swap
it was +48.09 to +78.51. The original frozen projection solved none
on New. We used 20,000 paired draws of the 24 original name-pair
clusters, seed 641. New had 84 of the 120 text successes. Eight-bit
input preserved 118/118 earlier raw successes and 114/116 earlier
eight-bit successes on Old, and solved 79 New panels.

For each crossed combination the full search needed 70% answers, half
the text-success panels and positive paired lower bounds over fixed,
unrelated and exchanged names. Old names with new verbs passed.
New names with old verbs cleared the individual answer floor
but retained only 11 of the required 60 text panels.

## Which words changed?

A [post hoc diagnosis](../dev/e5_memory/certify_roles.py) counts the
two names in their original positions. For direction only, “gave” and
“handed” are equivalent, as are “received” and “took”. This diagnostic
does not change the unrestricted ownership scores or the original rule.

| Raw records /384 | Exact sentence | Both names | Verb direction | Pairs of colliding sentences |
|---|---:|---:|---:|---:|
| Old | 384 | 384 | 384 | 0 |
| New | 346 | 346 | 384 | 7 |
| Old names, new verbs | 263 | 364 | 384 | 2 |
| New names, old verbs | 98 | 215 | 383 | 32 |

With new names and old verbs the projection changed “gave” to “handed”
179 times. Only one verb changed direction. It preserved the first
name in 222 events and the second in 335. When both names survived,
the reader got 558/564 answers right. When a name changed it got
172/460. This association suggests testing an intervention that
restores just the names while holding the rest of each sentence fixed.
It does not by itself identify a cause.

## Why the vocabulary check can now proceed

[F641](../00641-e5-vocab/README.md) found that 1,926 ordinary token IDs
share 56 input vectors. [F644](../00644-e5-canonical/README.md) recovered
all 337 probe vectors and logits but stopped on two real margins below
1e−12. Here all 151,643 ordinary IDs stayed eligible, grouped into
149,773 byte-distinct BF16 input rows. The lowest ID represents a row.
Literal ID recovery remained 252/256 on the unfamiliar probes.

All 32 controls passed, including reproducing the prior two flags and
all original scores. [Exact comparison](../dev/e5_memory/certify.py)
rescanned each flagged probe and compared all three candidates within
1e−10 using integer products. This certified the original winner in
each case. The margin remained 6.9361 × 10⁻¹³. The exact part applies
to that band, with no formal error bound on excluded scores.

On the task itself the smallest gap was 0.00002514. No flags, no
winners outside the training pool, and no disagreement between two
independent layouts. A [second exhaustive ranking](../dev/e5_memory/certify_write.py)
checked all choices before [reading](../dev/e5_memory/vocab_run.py).
The [CPU audit](../dev/e5_memory/certify_audit.py) checked input classes,
saved logits and scores, controls, panel identities and intervals.
The two float64 passes cost 1,725,384,960 cosine scores each, 13.34
and 13.72 seconds on one RTX 3090, excluding setup and language model
inference. This is a quality check on a tiny grammar. It establishes
neither arbitrary prose reconstruction nor open-ended retrieval.
The closed exam stayed sealed.

## Reproduce

Use the F627 and F634–F638 inputs, both stopped archives from F641
and F644, and Qwen revision aa8e72537993ba99e69dfaafa59ed015b17504d1.
The shared readout still prints its source study number F641 in
the run log. F647 uses a new output directory and its own audit.

```sh
cd llm-fundamentals/00647-e5-certify
out=$(mktemp -d)
make setup check OUT="$out"
make test audit roles OUT="$out"
```
