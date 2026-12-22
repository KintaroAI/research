# vm-00324 · When the spare becomes too selective

**Complete · 2026-12-22.** Source `exp/vm-00324` · [Plan](../tasks/00339-reserve.md) · [Admission](../dev/bound_route.py) · [Training](../dev/bound_train.py) · [Checks](../dev/bound_check.py) · [Makefile](Makefile)

**The spare trained 32 times and then stopped.** Every E history found the new slot by tick 500, but E scored only 1.00% at 6k. D stayed at 88.05%. The 6k result failed the continuation rule.

[Watch commitment and refusal](/home/user/data/research/visual-motor-agent/exp_00324/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00324/summary.json)

![Rapid recruitment followed by repeated refusals](images/accuracy.png)

## A single change

We gave [vm-00323](../00323-bound/README.md)'s adaptive writer one empty slot with the 15,808 private values and optimizer state of vm-00241 at 960k. It can claim the slot after 32 consecutive requests. The reader continues to use the closest committed center. The inherited bank, frozen shared matrices and vision, seed-333 E stream, AdamW rate 0.00030 and 31-tick wait stayed the same. Each eligible tick uses one current window of 24 frames and eight targets. Training uses no replay, labels or boundary information.

## How a correct assignment stopped learning

Ticks 1–31 requested the spare. Tick 32 committed the first key and trained the slot. Ticks 32–63 produced 32 consecutive updates. The new center then reached 32 observations, activating its own adaptive threshold. On tick 64 the best cosine was 0.9811 and the cutoff 0.9868. The writer refused, breaking the streak.

There were 199 spare proposals in total. Of these, 31 were held before commitment. The other 168 added keys. Only 32 could train. The other 136 were still waiting for a long enough streak. The log therefore counts 167 pauses including the 31 held requests. There were 5,801 refusals. The longest run of proposals after tick 63 lasted only six ticks.

The cutoff equaled the mean match of previously accepted keys to the current center. By tick 6,000 it had risen to 0.9894. Accepting only close matches kept the threshold high. No old slot received a write.

| Tick | Visual D % | Visual E % | Forced spare E % | E histories choosing spare | Updates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 6.30 | 6.47 | 0 / 896 | 0 |
| 500 | 88.05 | 1.00 | 1.00 | 896 / 896 | 32 |
| 3,000 | 88.05 | 1.00 | 1.00 | 896 / 896 | 32 |
| 6,000 | 88.05 | 1.00 | 1.00 | 896 / 896 | 32 |

At 6k A scored 86.34%, paired A+D 84.10% and food 60.84%. Old floors passed. E missed both the 80% target and the 60% threshold for extending a promising run. This is a single fresh slot on one recording. The high threshold was triggered by a short run of strongly correlated windows.

## Verification

The audit independently reconstructed the decisions and centers, checked all clocks, replayed the first 1,000 ticks and checked forecasts and scores. The closed exam stayed sealed. This experiment reuses the model and scoring code packaged in the previous tag. To reproduce from this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00317 and vm-00318 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00324` matched the source manifest and passed 142 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Give the adaptive threshold the same 0.05 tolerance already used to keep a previous writer. Check whether E learns and whether the looser cutoff lets E change D.
