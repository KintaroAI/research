# F575 · Which earlier passages are worth the lookup?

**Passed on stories · Stricter second-domain budget failed** · [Plan](../tasks/00563-recsa-defer.md) · [Checks](../tasks/00563-recsa-defer.json)

Keep the protected reader. Reopen a distant passage only after
the recent 512-token prompt loses to shorter local alternatives.

[Reader](../dev/recsa_defer.py) · [Policy](../dev/recsa_defer_data.py)
· [Comparisons](../dev/recsa_defer_score.py) · [Tests](../dev/test_recsa_defer.py)
· [Audit](../dev/audit575.py) · Source `9aec8861` · Tag `exp/00575`

**The extra condition cut passage calls on ordinary stories by
99.21%, from 15,525 to 123.** It preserved 85.1% of the extra
value specifically attributable to the earlier source after
interruptions. The same rule reduced play calls by 74.29%,
just short of the separate 75% test there.

### Two different four-bit tests

Every 32 subwords [F564](../00564-recsa-phase/README.md)
skips a lookup when 512 recent subwords explained the visible
text at least four bits better than 96 recent subwords. This can
leave many unhelpful calls. **Four** also requires that the
adaptive local model using 32, 96 and 512 subwords has actually
beaten the 512 model by four bits, a 16 to 1 likelihood ratio.
This second comparison accumulates from zero every 512 steps.
Only prior completed blocks count. The weights of the models
are frozen. The likelihood filters update after every observation.

Both arms keep the [F574 guard](../00574-recsa-warrant/README.md).
The reference for passage savings is Never, which still adapts
local context length and has both recent and full phrase voting.
We subtract savings on Removed from those on Interrupted for
the source-specific column. Gains are in bits per ending ID.

| Rule | Interrupted | Source-specific | Calls on interrupted windows | On unedited stories | On plays |
|---|---:|---:|---:|---:|---:|
| Original | .04586 | .04514 | 20,666 | 15,525 | 3,644 |
| Positive | .04339 | .04231 | 11,438 | 1,617 | 1,652 |
| Two | .04089 | .03982 | 10,079 | 315 | 1,189 |
| Four | .03942 | .03840 | 9,581 | 123 | 937 |
| Tail, last 64 IDs only | .03859 | .03743 | 8,198 | 70 | 558 |
| Pace, one scheduled chance in four | .01392 | .01272 | 6,023 | 5,445 | 1,386 |

The first two call columns have 32,768 possible reads each.
The plays have 11,264. Four covered 73.28% of the scored
interrupted endings, 1.03% of intact endings and 0.38% of
ordinary story positions. Its source-specific saving of
.03840 [.03590, .04099] cleared the 80% margin by .00229
[.00069, .00385]. Positive kept more of the gain. Tail's
margin interval crossed zero [−.00033, .00301].

On natural TinyStories, Four cost .000030 extra over the recent
anchor. The incremental effect of opening the selected passages
was −.000002 bits per ID. On the plays it was +.00111. The
[displacement test](../00574-recsa-warrant/README.md) is still
important there. These results show better allocation to
interrupted endings. They give little reason to open distant
passages on ordinary TinyStories.

### Scope and checks

These are issued calls computed by replay on all the original
forecasts. Each avoided call removes 126 locator vector scores
and a 128-ID passage forecast. Local scoring, indexing and
both phrase memories remain. Wall time was not measured.
The hardest untested case is the very first word back. Here
32–96 returning IDs precede the scored endings.

Run the [Makefile](Makefile) with fresh OUT for `make test preflight`,
inspect, then `make run verify`. Changing skipped passages to
invalid values left forecasts unchanged. Future perturbations,
both F574 endpoints, the bootstrap rules and both development
suites passed. Two fresh runs matched. The CPU audit checked
each call, joint probabilities, accounting and 5,000 paired
draws over triplets or circular blocks of 32,768 natural IDs.
