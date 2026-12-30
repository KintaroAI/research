# F306 · Does “dog” share a symbol with “puppy”?

**Complete · Literal matching failed** · [Plan](../tasks/00294-subword-symbols.md)
· [Analysis](../dev/subword_symbols.py) · [Tests](../dev/test_subword_symbols.py)
· [Audit](../dev/audit306.py) · Source `1fc2a01f` · `exp/00306`
· [Results](/home/user/data/research/llm-fundamentals/exp_00306/001_symbols/verified.json)

**In 324 of the 336 directed comparisons with a related animal,
the two 48-byte Synopsis addresses shared no symbols at all.**
Ignoring the few shared symbols retained the full 50.30% family
score. Preserving the matches while scrambling the dictionary
dropped the score to 25.07%. Chance was 25%.

## Two ways to read a symbol

Reuse [F290](../00290-subword-neighbors/README.md)'s 42 sets of
four familiar animal families in different stories, across the two
orientations and both directions. Compare actual saved IDs. In
[F286](../00286-subword-keyrate/README.md) each field has its own
4,096-entry table. Equality is meaningful only inside a field.
A 48-byte key has 32 fields. Split cosine into the dot products
from fields with matching and differing IDs, keeping the original
denominators. Compare also by literal match count alone.

| Address | All terms | Same ID terms | Different ID terms | Count | Scrambled |
|---|---:|---:|---:|---:|---:|
| Synopsis 48 B | 50.30% | 26.12% | 50.30% | 26.12% | 25.07% |
| Synopsis 12 B | 52.38% | 24.85% | 52.38% | 24.85% | 25.14% |
| Synopsis 3 B | 50.89% | 25.00% | 50.89% | 25.00% | 24.40% |
| Next 48 B | 52.08% | 27.60% | 51.79% | 27.75% | 25.66% |
| Next 12 B | 53.27% | 27.23% | 52.98% | 27.23% | 25.77% |
| Next 3 B | 43.75% | 25.89% | 42.86% | 25.89% | 25.75% |

Scrambled reassigns table rows identically on both sides, independently
for every field. Entries retain their literal matches. This intervention
changes row lengths and directions together. Average 64 permutations
on the same examples.

## Why Count fails

On the primary 48-byte Synopsis key, only 33 queries shared a field
with **any** candidate. There were 12 related pairs with a match
out of 336 and 22 unrelated ones out of 1,008. Every full address
was distinct. Count tied on 304 queries. Giving equal credit among
ties yielded 26.12% [23.74, 29.02], with 23.76% on the neutral
“pet” control. It trailed cosine by 24.18 percentage points
[18.38, 29.84]. All six Count screens failed.

Using only differing fields passed all six *family* screens. On
the primary address it yielded 50.30% [44.05, 56.25]. Scrambling
cost 25.23 points [19.21, 31.05]. Intervals use 5,000 paired draws
of whole galleries within orientation. The words and cases have
been tested repeatedly. The result supports comparing vectors from
these tables. It cannot establish a language of individual symbols
or general category knowledge. These addresses alone cannot restore
the text.

## Reproduce

Eight tests, both earlier reference panels, byte checks, separate
replay, CPU recount and both shared suites passed. No training,
model calls or closed exam. With [these archives](Makefile) run

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00294-subword-symbols.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
