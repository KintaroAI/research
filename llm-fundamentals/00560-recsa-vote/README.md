# F560 · Should an earlier question influence the next lookup?

**Both tests negative** · [Plan](../tasks/00548-recsa-vote.md) · [Checks](../tasks/00548-recsa-vote.json)

Use recent lookup lists as evidence for which neighborhood to read.

[Reader](../dev/recsa_neighborhood.py) · [Vote](../dev/recsa_vote_policy.py)
· [Tests](../dev/test_recsa_vote.py) · [CPU audit](../dev/audit560.py)
· Source `0993c1cd` · Tag `exp/00560`

**Keep the first hit.** Earlier lookups helped relative to a vote
based only on the current eight candidates. Neither vote justified
replacing the first choice from [F558](../00558-recsa-protected/README.md).
Each lookup still opened one 128-token neighborhood and then
used F558's conservative mixture.

| Which address wins | Earlier text touched / 8,192 | Stories touched / 2,048 | Bits per interrupted ID | Extra address comparisons per story |
|---|---:|---:|---:|---:|
| First by similarity | 5,691 | 1,949 | 2.67176 | 0 |
| Cluster, current eight | 4,581 | 1,751 | 2.68020 | 256 |
| Trail, last four lists | 4,975 | 1,671 | 2.67498 | 1,920 |
| Wrong, rotate earlier lists | 4,460 | 1,718 | 2.68167 | 1,920 |
| Carry, retain only past winners | 4,632 | 1,743 | 2.67908 | 366 |

A vote counted every hit within 96 subwords, halving its influence
for each block back in time. Trail saved .00522 [.00391, .00647]
versus Cluster and .00669 [.00521, .00816] versus Wrong. Relative
to First it **lost .00322** [.00070, .00576]. The corresponding
saving after subtracting the change on Removed was −.00331.
Cluster lost .00843 [.00609, .01076] against First. Both met the
intact and removed safety limits. The benefit of history over a
weaker rule does not establish a better retrieval procedure.

Trail found **fewer distinct stories** than Cluster even though
it had more reads touching the true prefix. Repeated contact with
one good address can coincide with persistent misses elsewhere.
Both variants discard the size of the locator's preference for
its best candidate. The next control should retain that ranking
and use independent evidence from the words already read.

## Checks and limits

Use a fresh OUT and run `make test preflight`, inspect, then
`make run verify` with the [Makefile](Makefile) on an RTX 3090.
An early test incorrectly assumed that a rotated random list
could never affect its tie fixture. Giving the rotated fixture
the same isolated positions fixed that assumption. The scalar
control and batched selection agreed. The disjoint oracle pilot
saved .85862 and the prices of all 96 identity cases matched.
We replayed the full run and reconstructed addresses, prompts,
costs, posterior bounds and all 5,000 paired whole-triplet
bootstrap draws on CPU. Both development suites passed.

The original run at `523a056c` used the same driver filename as
F475. We restored the byte-identical F475 file, passed its tests
and repeated F560 with the uniquely named driver at `0993c1cd`.
The second replay is under `exp_00560/confirm/001_vote`. All
forecast files and results match the first archive, with only
the code and setup bindings changed. No model training. These
are controlled interruptions and true preceding words in the
same open stories as F558.
