# F494 · A second reader could use the address on different stories

**Recall passed. The joint result was inconclusive.** Repeating the
[F489](../00489-recsa-relay/README.md) procedure on the other 384
edited open stories gave **87 interrupted wins versus two** for
the recipient alone. General word prediction improved on average.
The 148 name-like targets left too much uncertainty to pass the
separate test for this group.

[Plan](../tasks/00482-recsa-delegate.md) · [Checks](../tasks/00482-recsa-delegate.json)
· [Requests](../dev/recsa_requests.py) · [Runner](../dev/recsa_delegate.py)
· [Tests](../dev/test_recsa_delegate.py) · [CPU audit](../dev/audit494.py)
· Source `09c28fa3` · Tag `exp/00494`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00494/001_delegate/verified.json)

## Who finds the evidence and who uses it?

Freeze both readers. The trained F461 head selects one earlier location
among 64 visited leaves. The F420 recipient opens its group at the
final question in all heads and layers. The address fits in 12 bits
at 4K. Obtaining it takes a separate neural pass. The recipient's
earlier states stay unchanged. Neither model sees an edit location or
answer. Displaced uses the F461 sender trained on shifted labels.
Nearby perturbs the transmitted address. The same 3,072 extra IDs
precede the story in Lead and interrupt it in Gap.

| Reader | Lead pairs /384 | Gap pairs /384 | Lead first /768 | Gap first /768 |
|---|---:|---:|---:|---:|
| Free recipient | 257 | 2 | 318 | 38 |
| Nearby | 270 | 30 | 338 | 58 |
| Displaced | 266 | 30 | 329 | 53 |
| Relay | 268 | 87 | 346 | 95 |
| Sender alone | 159 | 137 | 303 | 288 |

Each pair requires choosing the right name over its alternative
on **both** edits. First counts full vocabulary wins individually.
Relay sent the right group on both edits in 125 interrupted pairs.
It gained 85 [69, 101] over Free, 57 [41, 73] over Displaced and
57 [43, 72] over Nearby. The two placements combined yielded 59
[26, 91] more than Sender. Choose Sender alone on interruptions
if that is the only distribution you care about. This comparison
assumes equal placement frequencies and does not measure a policy
that detects an interruption.

## General forecasts

Use the final 32 next IDs on each of 120 open 4K windows. With
3,840 targets the two-pass method cost 2.06447 bits per subword
against Free's 2.08278, saving .01832 [.00393, .03445]. First
choices changed 145 times and correct predictions rose from 2,451
to 2,456. Loss increased on 1,333 targets, at worst by 4.50 bits.
Nearby saved .00610 [−.00574, .01882].

The name-like subset changed by −.01466 [−.10241, +.07873] bits.
Its upper bound missed the +.05 guard. The overall upper bound
passed +.002. All intervals resample entire stories or windows
5,000 times. These are previously studied open data. The test
does not establish general safety, 16K transfer or equal speed.

## Reproduce

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
in this directory with the listed archives and F146 shards.
Eight F489 examples matched in both placements at setup. A fresh
process reproduced the full run. CPU checks recovered addresses,
scores, costs and decisions. Both development suites passed.
