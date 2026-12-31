# F574 · Can we protect a good short memory and still read distant passages?

**Protection passed · Passage value on natural text failed** · [Plan](../tasks/00562-recsa-warrant.md) · [Checks](../tasks/00562-recsa-warrant.json)

Pair a short continuation predictor with the more costly
passage and phrase reader. Check memory-specific gains on
interrupted stories and costs on uninterrupted text.

[Runner](../dev/recsa_warrant.py) · [Memory](../dev/recsa_warrant_data.py)
· [Analysis](../dev/recsa_warrant_score.py) · [Tests](../dev/test_recsa_warrant.py)
· [Independent audit](../dev/audit574.py) · Source `15c5f28c` · Tag `exp/00574`

**Start with 95% of the probability on recent memory.** Change
those odds each time the next observed word supports one path
more than the other. This kept 99.2% of the passage-specific
savings on interrupted endings while costing .000036 bits per
token on unedited stories. It still made all the lookups.

| Bits per ID | Interrupted | Removed | Intact | Original stories | Plays |
|---|---:|---:|---:|---:|---:|
| Local512 | 2.91773 | 2.91773 | 2.47415 | 2.061463 | 9.97432 |
| Anchor, Local512 with recent votes | 2.90821 | 2.90821 | **2.45789** | **2.058019** | 8.71930 |
| Copy, adaptive local with full votes | 2.72532 | 2.73390 | 2.46562 | 2.061763 | 8.09605 |
| Both, add passages to Copy | **2.67886** | **2.73293** | 2.46646 | 2.062604 | **8.09271** |
| GuardCopy, 5% initially on Copy | 2.73410 | 2.74274 | 2.45801 | 2.058047 | 8.10448 |
| Guard, 5% initially on Both | 2.68824 | 2.74203 | 2.45804 | 2.058055 | 8.10115 |

### How much of the benefit really comes from passages?

The first three columns score the same 128-token endings in
2,048 [F572 triplets](../00572-recsa-vspans/README.md).
Most of the .21997 gain from Anchor to Guard on Interrupted
came from changing local context and allowing longer copy
matches. Comparing to GuardCopy isolates .04586 [.04299,
.04888] from opening passages. Subtract the same improvement
on Removed and .04514 [.04231, .04813] remains. Before the
outer guard this difference was .04550. On Intact the cost
over Anchor was .000147 [.000041, .000246].

On the [two uninterrupted texts](../00567-recsa-tape/README.md)
the same rule did **not** demonstrate a passage-specific gain.
It lost .000008 on stories versus GuardCopy, saving just .000006
[−.000004, .000017] over displaced reads. On the plays it beat
GuardCopy by .003334 but displacement left only .000095
[−.000314, .000531]. The weak model benefits from longer
literal history, especially [line structure](../00570-recsa-backoff/README.md).
Continuous F569 calibration of the recent vote alone cost
2.057882 on stories and 8.67242 on plays. F574 resets all
calibration every 512 tokens and still has the same prior text.

| Initial full probability and reset | Passage gain less Removed | Intact cost over Anchor | Ordinary story cost over Anchor | Decision |
|---|---:|---:|---:|---|
| 50%, 512 | .04536 | .00149 | .001134 | Negative |
| 5%, 512 | .04514 | .00015 | .000036 | Passed |
| 1%, 512 | .04492 | .00003 | −.000019 | Passed |
| 5%, 128 | .04340 | .00017 | .000041 | Passed |

At 5%, the full path received mean weight .869 on Interrupted
endings, .828 on Removed, .038 on Intact, .033 on natural
stories and .940 on the plays. The weights respond to any
predictive advantage, including generic context shortening.

### Safety and verification

Over a full 512-ID window or prefix from reset, the primary rule
can cost at most −log2(.95) = .07401 bits more than Anchor.
1,951 of 2,048 original story windows lost some probability.
One prediction cost 4.74 extra bits there. One intact ending
lost 5.94 bits and an individual token 12.78. These can exceed
the bound because earlier gains pay for later mistakes.

Use the [Makefile](Makefile) with fresh OUT for `make test preflight`,
inspect, then `make run verify`. Source hashes, pre-update weights,
shifted regimes, the prefix cap and threshold fixtures passed.
A fresh process reproduced the forecasts and decisions. A
separate audit checked joint likelihoods, exposures, intervals
and decisions. Both development suites passed. The 5,000 paired
draws sample triplets or 32,768-token circular blocks. All
panels were reused. No training, wall-time claim or closed exam.
