# F194 · Changing the adjective moved the direct failure

**Blocked at admission · 29 December 2026** · [Plan](../tasks/00182-latent-pair.md) · [Direct readouts](/home/user/data/research/llm-fundamentals/exp_00194/001_pair/direct.json) · [Interactive overview](/home/user/data/research/2026-12-29-search/index.html)

**The same noun can be almost perfectly readable or usually
corrupted depending on the adjective.** Replace big with new
in the [F193](../00193-latent-edits/README.md) validation test.
Keep the original 75% threshold on every unmodified pairing.
There were 1,024 arbitrary 120-byte prefixes per phrase. No
training, selection on report outcomes or edited report reads.

| Direct phrase | Exact | Rate | Frequent incorrect reading | Count |
|---|---:|---:|---|---:|
| new cat. | 947 | 92.48% | ne. cat. | 33 |
| red cat. | 988 | 96.48% | red cit, | 9 |
| new dog. | 163 | 15.92% | ned wog. | 295 |
| red dog. | 994 | 97.07% | red doge | 11 |

The pooled result was 75.49%. On `new dog.` the third byte was
wrong 600 times and the fifth 560 times. Other common responses
were `ned dog.` (287) and `new wog.` (260). In F193 the reader
produced `bic cat.` for `big cat.` 700 times. It recovered
`big dog.` 1,002 times. The letters on either side of the space
are a useful diagnostic. The errors alone cannot tell us whether
the source, encoder or recipient confuses them. The same prefixes
and red phrases were reused. These are controlled diagnostic
examples from one start. The held edit test remains unanswered.

## Reproduction

[Driver](../dev/latent_pair.py) · [Shared test](../dev/latent_edits.py) · [Audit](../dev/audit_latent_pair.py) · [Tests](../dev/test_latent_pair.py) · [Makefile](Makefile).
Use the F146 cache, F157, F190, F191 and F193 archives on the 4090.
Run `make test preflight audit` and stop. The edit code is
`b8b614b4`. Direct checks failed before any edits were evaluated.
Four CPU tests and the topic suite passed. Repeated preflight
matched byte for byte. The validation audit regenerated the exact
counts of both studies and saved the frequent errors per phrase.
The closed exam was untouched.

For the [guide generator](../dev/search_guide.py), redirect its
standard output to `~/data/research/2026-12-29-search/index.html`
next to the existing llm-fundamentals data directory. Both chart
settings and the 32 links were checked locally at five widths.
