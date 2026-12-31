# F567 · What does the memory reader do on uninterrupted original text?

**Retrieval negative · Safety and call budgets passed** · [Plan](../tasks/00555-recsa-tape.md) · [Checks](../tasks/00555-recsa-tape.json)

Measure retrieval on complete consecutive sections of two open
corpora using the 512-step schedule of F564.

[Runner](../dev/recsa_tape.py) · [Source](../dev/recsa_tape_data.py)
· [Scoring](../dev/recsa_tape_score.py) · [Tests](../dev/test_recsa_tape.py)
· [Audit](../dev/audit567.py) · Source `e6fe9d00` · Tag `exp/00567`

**The reader did not establish useful retrieval on either stream.**
On the open TinyStories sequence the simplest 512-ID context was
best. On the plays, substituting a displaced passage for the
selected memory preserved most of the gain over adaptive Local.
The original model performs poorly on Shakespeare. A benefit from
seeing its general style could look like recalling a specific line.

| Forecast, lower is better | Stories bits/ID | Stories bits/byte | Plays bits/ID | Plays bits/byte |
|---|---:|---:|---:|---:|
| 512 recent | 2.06146 | .49844 | 9.97432 | 3.70093 |
| Adaptive Local | 2.06398 | .49905 | 9.97044 | 3.69949 |
| Always read | 2.06527 | .49936 | 9.96461 | 3.69733 |
| Four-bit threshold, History | 2.06482 | .49925 | 9.96743 | 3.69837 |
| Zero-bit threshold, Equal | 2.06426 | .49911 | 9.96840 | 3.69873 |
| History, adjacent text | 2.06424 | .49911 | 9.96953 | 3.69915 |
| History, displaced read | 2.06488 | .49926 | 9.96773 | 3.69848 |

On TinyStories, History lost .000842 [.000812, .000870] against
Local, and .000585 [.000540, .000630] against the adjacent option.
It saved just .000052 relative to displacement. It hurt 5,471 of
8,192 windows of 128 positions versus Local. History skipped 52.62%
of calls. Protection versus 512 held with a .00336 cost. An
individual prediction could cost 5.06 extra bits versus Local.

On the plays, History saved .003010 [.002336, .003738] over Local
and .002098 [.001648, .002578] over adjacent text. Against displaced
reads it saved .000299 [−.000166, .000795], below .0005 with no
clear advantage. It harmed 1,155 of 2,816 windows versus Local and
skipped 67.65% of calls. Always reading had the lowest loss here.
This experiment does not isolate the effect of displacing its reads.

## Scope and verification

No gaps, target labels or copies were inserted. We scored
1,048,576 consecutive IDs of F257 open report and 360,448 of
TinyShakespeare. Neither contained a scoring-aligned block of
128 IDs matching any full window in F257 training. Partial
repeats and prior development use of the corpora remain possible.
The prior words are always real. The 5,000 circular bootstrap draws
sampled runs of 32,768 tokens to retain much of the overlap of
successive histories. This describes variation within two specific
streams, with no independent authors or repetitions.

The replay rebuilt the 1,024-entry index over 15,744 old IDs
for every 512 predictions, encoding 2,097,152 and 720,896 keys.
Each rebuild creates 2,046 non-root nodes counting those leaves.
There were 4,128,768 and 1,419,264 query comparisons respectively
before gating. History would have made 15,525 and 3,644 lookups
of 126 comparisons each. The replay also computed every skipped
lookup for controls. No timing or speed claim.

Run the [Makefile](Makefile) with fresh OUT on an RTX 4090.
Use `make test preflight`, inspect, then `make run verify`.
F257 tokenization restored all 1,115,394 play bytes. Disjoint
natural pilots ran on 32 windows each after a supplied-address
control on the original interrupted pilot and exact alignment
checks against the earlier reader. Fresh replay, CPU checks of
source spans, sample searches, prompt hashes, prices, bounds,
bootstrap and decisions and both development suites passed.
