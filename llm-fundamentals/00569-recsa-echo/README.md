# F569 · Is it useful to remember what came next?

**Continuation benefit passed · A longer history helped only on the plays** · [Plan](../tasks/00557-recsa-echo.md) · [Checks](../tasks/00557-recsa-echo.json)

Associate exact earlier phrases with their observed continuations,
and let past outcomes determine how often to rely on those votes.

[Rolling index](../dev/recsa_echo.cpp) · [Python interface](../dev/recsa_echo_index.py)
· [Runner](../dev/recsa_echo.py) · [Scoring](../dev/recsa_echo_score.py)
· [Tests](../dev/test_recsa_echo.py) · [CPU audit](../dev/audit569.py)
· Source `a5ff062e` · Tag `exp/00569`

**The same continuation rule benefited from different memory
lengths in the two streams.** In uninterrupted TinyStories,
a rolling 512-token memory beat the longer one. The plays
benefited substantially from keeping 16,384 tokens. The base
model trained on TinyStories was very weak on Shakespeare to
begin with. This could be adaptation to frequently repeated
words, character names and line structure.

| Bits saved per predicted ID vs Local512 | TinyStories | Plays |
|---|---:|---:|
| Use unrelated values 17 places earlier | −.0000003 | .04073 |
| Fixed 1% copy, 16,384 | .00122 | .81714 |
| Adaptive copy, 512 | **.00358** | 1.30190 |
| Adaptive copy, 16,384 | .00193 | **1.91156** |
| Adaptive copy, 16,384 added to F567 History | −.00146 | 1.92591 |

The long vote saved .00193 [.00154, .00233] on the stories,
and 1.91156 [1.77893, 2.03761] on the plays. Compared to keeping
only 512 it lost .00165 [.00137, .00197] on stories and gained
.60966 [.54197, .67850] on the plays. Its advantage over using the
same addresses with displaced values was .00193 and 1.87083. The
last row combines this reader with neural passage retrieval. The
extra option cost .00339 on stories and gained .01435 on the plays
versus long votes without retrieval. This was a secondary diagnostic.

## How it predicts

At each step a pair of consecutive token IDs points to at most the latest
16 earlier occurrences in a bounded index. Extend the exact match
backwards up to 16 IDs. All candidates tied for the longest match
vote for what originally followed them. No match means no change.
After scoring, append the actual word and expire the oldest. This
allows past answers as soon as they are visible. F349 used a
separate archive. Here the text itself supplies the examples.

Four small probability tables track the likelihood of six possible
copy weights, including zero. Match lengths of 2, 3, 4–7 and 8–16
each have their own table. At prediction use the current weighted
average, then update it in proportion to how well each option
predicted the observed token. This gives the reader permission to
ignore bad votes. Long ended with most probability on 1/1024 for
two-ID matches and 1/128 for the other three groups in TinyStories.
For the plays it preferred 1/4, 1/4, 1/2 and 1/2.

The largest allowed loss per token is one bit. Keeping .95 prior
mass on zero for each group limits the accumulated extra loss to
−4 log₂(.95) or .296 bits over a complete stream, with no reset.
The cap covers a prefix from the start. It does not protect every
recent segment if the data distribution changes.

## Work and verification

Long found candidate continuations at 703,937 of 1,048,576
TinyStories tokens and 211,041 of 360,448 play tokens. It inspected
6,018,283 and 1,950,340 prior occurrences, with 11,634,899 and
6,153,862 extra ID comparisons. The live implementation stores
one link per position, H + 17 recent IDs and at most H active
pair entries. It uses expected constant-time hash operations,
with caps on candidate and phrase comparisons. No timing claim.

Use [Makefile](Makefile) with a fresh OUT, run `make test preflight`,
inspect, then `make run verify`. An initial build pointed at the
wrong C++ filename. After correction, tests checked overlap, ties,
expiration, repeats, invalidation of unseen suffixes, planted copying
and prices. A fresh process reproduced every result. Separate CPU
reconstruction sorted earlier pairs and checked each target's
candidate counts, winning support, matched lengths and votes. Joint
likelihoods reproduced sequential costs. Both development suites
passed. Intervals use 5,000 circular draws of 32,768-token blocks
of the realized prices. These are two reused open texts. The
posteriors keep adapting across blocks. The test cannot distinguish
memorizing surface conventions from understanding a scene.
