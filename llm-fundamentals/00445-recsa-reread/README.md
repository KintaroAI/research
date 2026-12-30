# F445 · Rereading the fragment recovered 34 extra pairs but damaged intact recall

**Primary negative. Surrounding text passed.**
[Plan](../tasks/00433-recsa-reread.md) · [Checks](../tasks/00433-recsa-reread.json)
· [Splice](../dev/recsa_splice.py) · [Reader](../dev/recsa_reread.py)
· [Tests](../dev/test_recsa_reread.py) · [Audit](../dev/audit445.py)
· Source `7bc879b1` · `exp/00445`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00445/001_reread/verified.json)

**Holding the chosen address fixed, changing how the reader saw it
raised interrupted wins from 26 to 60 at 4K and from 17 to 38 at
16K.** Always replacing nearby words was costly. At 4K intact recall
fell to 62, short of the required 66. Just reading the most recent
tokens scored 85.

## Read words again

Keep the [F441](../00441-recsa-locate/README.md) locator, questions
and frozen reader. Forced opens the selected group in full-length
recursive attention. All other methods read the most recent 1,024
visible IDs. Copy overwrites 49 IDs immediately before the last 32
with the selected word and its 24 neighbors on either side. Single
overwrites only that word. Wrong copies a shifted fragment. Supplied
uses a privileged address, available here only for interruptions.

| Extra text | Recent | Forced | Wrong | Single | Copy | Supplied |
|---|---:|---:|---:|---:|---:|---:|
| Before, 4K | 85 | 73 | 69 | 83 | 62 | — |
| Between, 4K | 0 | 26 | 0 | 8 | 60 | 98 |
| Before, 16K | 85 | 72 | 61 | 85 | 63 | — |
| Between, 16K | 0 | 17 | 1 | 5 | 38 | 102 |

Strict two-edit wins out of 128. At 4K the interrupted gains were
+34 [24, 44] over Forced and +52 [41, 63] over Single. The 16K
changes were +21 [12, 30] and +33 [23, 43]. Brackets are paired
95% intervals, 5,000 story draws. When lookup found the exact name
position, Copy solved 46 of 55 and 31 of 39. It can also succeed
when a nearby selection contains the name. Recent gets identical
inputs for both interrupted edits and necessarily scores zero.

These effects combine local placement, truncation, the width of
exposed text and removing a forced route. The reader might use
the neighbors to bind a name to events or simply benefit from
a more plausible string. This test cannot distinguish them. A next
control should protect recent words and allow the reader to decline
a search. The locator still scans every eligible name at one known
question. The same open names and topics are reused throughout.

## Checks

Use the [Makefile](Makefile), GPU 0, F441 inputs, F146 CACHE and
a fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. Reproduced F431 short scores, checked hidden
answer isolation and all splices. Fresh-process replay matched.
A separate CPU audit reconstructed inputs, paired wins, uncertainty
and decisions. Both development suites passed. No parameter updates.
