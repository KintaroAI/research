# F535 · Refusing half the reads reduced harm on ordinary text

**Negative on safety. Inconclusive on assignment.**
[Plan](../tasks/00523-recsa-naturalguard.md) · [Checks](../tasks/00523-recsa-naturalguard.json)
· [Source](../dev/recsa_natural_source.py) · [Runner](../dev/recsa_naturalguard.py)
· [Reader](../dev/recsa_natural_reads.py) · [Decisions](../dev/recsa_natural_policy.py)
· [Tests](../dev/test_recsa_naturalguard.py) · [CPU replay](../dev/audit535.py)
· [Source checks](../dev/audit535_source.py) · Source `f1f683a2` · Tag `exp/00535`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00535/001_naturalguard/verified.json)

[F530](../00530-recsa-decoy/README.md)'s nearby check protected
the reader against deliberately misleading copies. On ordinary
text it saved **.000934 bits per subword** against the frozen
[F525](../00525-recsa-call/README.md) caller, paired 95% interval
[.000584, .001313]. Accepting the same number of calls at random
gave nearly identical savings. The check still cost .01455 bits
on names with no matching eligible remote mention, above the
.010 limit. Staying local had the best overall loss.

## Every next wordpiece counts

Use 512 new windows from open TinyStories shards 35–38, 128 per
shard. Each window has 16,385 F257 wordpieces from complete
stripped stories joined with two newlines, with the unused tail of
the last story discarded. Predict each of the last 128 tokens
from its visible prefix. No question time or name flag reaches
the policy. The reader sees real words at the next step and each
extra read affects only the current prediction.

* **Local** keeps the original Age4 forecasts.
* **Always** searches [F444](../00444-recsa-index/README.md)'s
  content tree using the F441 locator, beam eight, among mentions
  at least 512 positions old. [F521](../00521-recsa-trigger/README.md)
  opens the strongest group's eight keys at apparent ages 128
  through 121 when they lie outside the exact band.
* **Learned** requests this read when F525's score for the latest
  32 visible tokens exceeds −2.21875. **Guard** additionally
  requires the selected remote cosine to exceed the best match
  56–511 positions back by more than .00001. Four calls had
  no such nearby candidate and were allowed.
* **Uniform** gives the exact expectation of accepting Guard's
  count uniformly among Learned's calls within each window. This
  offline control uses later read counts. Weight outcomes by
  inclusion probability, keeping the predictions discrete.

## Loss and top choices

Local averaged 2.0395 bits per wordpiece. Positive extra bits
mean worse forecasts than Local. Gained and lost count changes
in the correct top choice against Local. Fractional counts for
Uniform are expectations.

| Policy | Accepted | Extra bits [95%] | Correct /65,536 | Gained | Lost | Cost >2 bits |
|---|---:|---:|---:|---:|---:|---:|
| Local | 0 | 0 | 42,339 | 0 | 0 | 0 |
| Always | 65,536 | .004022 [.003083, .005050] | 42,289 | 247 | 297 | 14 |
| Learned | 8,426 | .001791 [.001301, .002301] | 42,319 | 44 | 64 | 9 |
| Guard | 4,176 | .000857 [.000557, .001176] | 42,327 | 15 | 27 | 5 |
| Uniform | 4,176 | .000860 [.000602, .001132] | 42,331.0 | 21.4 | 29.4 | 4.5 |

Guard saved .0000027 bits against Uniform [−.000155, .000145].
The interval includes zero. Of the 4,250 refusals, 2,246 removed
a harmful read, 1,994 blocked a helpful one and ten made no
difference to target loss. Only **one refusal** was within .00001
of a tie. The matched exact copies in F530 made ties much more
important. The five large harms with Guard included two names.

| Targets | Count | Learned extra | Guard extra [95%] | Uniform extra | Guard reads |
|---|---:|---:|---:|---:|---:|
| Other | 62,921 | .001224 | .000728 [.000470, .001001] | .000698 | 3,680 |
| Names | 2,615 | .015418 | .003953 [−.000393, .009220] | .004757 | 496 |
| No remote spelling | 349 | .044524 | .014552 [.004392, .028985] | .014999 | 67 |
| Distant only | 253 | −.007250 | −.004009 [−.012874, .002177] | −.003607 | 26 |

Names use the fixed 404 F441 token IDs. The last two rows are
subsets. Distant only requires the target spelling among eligible
remote mentions and no match in the latest 512 tokens. The check
cost .00324 bits here compared with Learned [.00049, .00673].
A repeated spelling across unrelated stories need not refer to
the same character. The missing-spelling group had zero top
choices gained or lost under Guard despite its increase in loss.

The 12.86% search rate passed the 15% cap. Upper bounds passed
.002 overall and .05 on names. Both point and upper bound failed
.010 on missing spellings. The interval still includes .010.
Intervals use 5,000 paired draws of 128 whole windows within
each shard, seed 5351. The registered point miss determines the
negative verdict. There is no clear assignment benefit beyond
reading less.

## Work, source checks and limits

Guard still paid for all 8,426 searches. Both Learned and Guard
ran the 32-token caller 65,536 times and needed 1,014,179 remote
tree scores over 5,376,616 eligible records across calls. Guard
added 155,066 nearby comparisons and 8,426 repricings. Of 4,176
accepted reads, ten fell inside the exact band and used Local.
Learned had 20 such cases. Uniform matches accepted counts
before fallback.

Offline evaluation compared both forecasts at all 65,536 positions
in 512 full Age4 passes with a temporary branch for each query.
This cost 7,890,591 tree comparisons and embedded 336,975 eligible
keys across windows, 524,288 rows after padding. The tree was built
3,130 times as eligible prefixes changed. This study tests
forecast quality. It does not establish update complexity or speed.

Canonical document exclusions covered the F146 cache, known
name panels through F528 and duplicates in this sample. The
45,044 selected documents were distinct under that check. No
final 128-token span matched F257 training exactly. Of 536
matching 32-token caller contexts, only six triggered a search,
and all six were accepted. These are open development shards.
The closed exam remained sealed.

Use the [Makefile](Makefile) with a fresh OUT, the F146 cache
and the archived dependencies. Run `make test preflight` with
the RTX 4090 reader and caller first and RTX 3090 locator second.
Inspect and admit, then `make run verify`. Checks reproduced all
15,360 prior caller outputs and costs, two complete F521 forecast
windows, their F459 embeddings and beam choices. Changing hidden
suffixes preserved earlier results. Fresh replay matched every
logit. Independent CPU source, overlap, tree, distribution and
decision checks and both development suites passed.
