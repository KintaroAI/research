# F459 · Retrieval on ordinary words exposed a cost hidden by edited questions

**All three gates failed.** [Plan](../tasks/00447-recsa-ordinary.md)
· [Checks](../tasks/00447-recsa-ordinary.json)
· [Reading](../dev/recsa_types.py) · [Scoring](../dev/recsa_ordinary.py)
· [Tests](../dev/test_recsa_ordinary.py) · [CPU audit](../dev/audit459.py)
· Source `6ad8b96e` · `exp/00459`

Restricting retrieval to 404 name-like IDs retained 169 of 179
interrupted wins by count at 4K. It protected all words outside
that set. **On 588 ordinary name-like targets it cost .618 bits
each.** This is more than twelve times the .05-bit tolerance.
[F452](../00452-recsa-unseen/README.md) measured a question that
we knew in advance would need a name. An agent running the same
retriever continuously faces a different problem.

## Every query, including uneventful ones

Use the final 128 next-token forecasts in 120 disjoint open
windows. Each starts with over 16,000 visible IDs. Supply the
actual previous IDs. Use the same frozen 1,024-position reader
and F441 locator as F452. Copy overwrites 49 tokens just before
the last 32 with the retrieved passage. Relative blends those
forecasts with Recent using near and remote match scores.
Typed preserves Recent's total mass on name-like IDs and every
probability outside the set. Inside it, mix the two conditional
forecasts with the same weight. Selective requires Recent to
assign the set at least .10 probability before trying Typed.

| Policy | Bits/ID | Excess overall, 95% interval | Excess on names, 95% interval | Excess elsewhere | Top ID correct /15,360 |
|---|---:|---:|---:|---:|---:|
| Recent | 2.07322 | 0 | 0 | 0 | 9,701 |
| Copy | 2.50652 | .43330 [.40140, .46734] | 2.12071 [1.81170, 2.43535] | .36613 | 8,923 |
| Relative | 2.25702 | .18380 [.15940, .20933] | .69670 [.53644, .86582] | .16338 | 9,258 |
| Typed | 2.09686 | .02364 [.01799, .02952] | .61756 [.48292, .76631] | 0 | 9,644 |
| Selective | 2.09507 | .02185 [.01621, .02779] | .57080 [.43471, .72119] | 0 | 9,644 |

Paired 95% intervals, 5,000 whole-window draws with seed 4591.
The average excess loss limit was .002 bits. Typed's 99th
percentile harm fell to .265 from Relative's 4.168. Its worst
case still cost 13.10 extra bits. Relative hurt 487 forecasts
by over two bits, Typed 59, Selective 55 and Copy 1,129. The
training-derived subset includes capitalized words other than
names and excludes some real names.

The offline calculation formed 77,966 keys and scored 9,652,853
remote and 289,175 near comparisons. Every comparison considered
only eligible visible prefixes. Selective would use 681,634
comparisons on 1,052 queries (6.85%), including 520 of 588
eligible targets. This replay computed all views. Search remains
exhaustive, and we make no claim for end-to-end speed.

## Deliberate edits to earlier names

| Paired wins /384 | Recent | Copy | Relative | Typed | Selective |
|---|---:|---:|---:|---:|---:|
| Intact 4K | 283 | 198 | 270 | 273 | 277 |
| Interrupted 4K | 0 | 179 | 170 | 169 | 129 |
| Intact 16K | 284 | 192 | 264 | 263 | 269 |
| Interrupted 16K | 0 | 122 | 118 | 117 | 87 |

Each pair requires two correct preferences. Relative and Typed
clear the 90% retention threshold on all four panels. Selective
misses interrupted recall at both lengths. These counts compare
only two possible names. [F462](../00462-recsa-limit/README.md)
will measure unconditional true-name probability and the effect
of protecting every ID against a large loss.

## Integrity and reproduction

Padding locator batches to fixed sizes removed .00177 cosine
differences from evaluating different batch shapes. The first
admitted attempt stopped on a 1.87e−14-bit difference from
archived scores. Matching the normalization batch alone left
the difference unchanged. Keeping raw BF16 logits bit for bit
throughout, removing a temporary FP16 conversion, restored exact
agreement. The next gate reproduced **all** archived Recent and
Copy scores, with objectives unchanged. Earlier logs are retained.
Changing later tokens, checking each rolling prefix against
independent extraction and testing absent candidates all passed.
Fresh forward replay was exact. The CPU audit recomputed decisions
from stored BF16 bits and independent vocabulary distributions.

Run the [Makefile](Makefile) on GPU 0 with the F146 cache, F452
inputs and a fresh OUT. Use `make test preflight`, then
`make run verify`. Data including the disqualified run are in
`~/data/research/llm-fundamentals/exp_00459/`.
