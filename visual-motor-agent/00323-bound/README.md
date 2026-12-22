# vm-00323 · Can the router refuse similar letters?

**Complete · 2026-12-22.** Source `exp/vm-00323` · [Plan](../tasks/00338-bound.md) · [Admission](../dev/bound_route.py) · [Diagnostic](../dev/bound_diagnostic.py) · [Training](../dev/bound_train.py) · [Checks](../dev/bound_check.py) · [Makefile](Makefile)

**The adaptive cutoff preserved 88.05% D and learned nothing about E.** The fixed cutoff admitted most E windows, giving 87.91% E and just 3.75% D by tick 6,000. A refusal rule that worked on visually distinct Breakout needed a different cutoff for letters.

[Watch the writers and forecasts](/home/user/data/research/visual-motor-agent/exp_00323/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00323/summary.json) · [Static diagnostic](/home/user/data/research/visual-motor-agent/exp_00323/diagnostic.json)

![Fixed and adaptive refusal on E](images/accuracy.png)

## The change

In the figure, Full shows vm-00318 with no refusal gate. The 0.5 minimum applies to Fixed and Radius.

Both policies used the first 6k ticks of [vm-00318](../00318-competition/README.md)'s seed-333 stream from the same [vm-00317](../00317-absence/README.md) Steady checkpoint. Each tick presents a completed 24-frame history plus eight targets. Training can update one private vector with AdamW at 0.00030 after 32 consecutive identical proposals. The three-slot bank is full. Shared matrices and vision are frozen. There is no experience replay, task label or switch signal.

The fixed writer from [vm-00320](../00320-veto/README.md) refuses when no slot of matching familiarity reaches cosine 0.5. Radius changes this only for high reference errors and a winning center holding at least 32 keys. It raises the cutoff to the maximum of 0.5 and the length of the accumulated key sum divided by the key count. For unit keys the ratio is their mean cosine similarity to their current center. This is about 0.833 for D. Both writers retain the previous eligible slot within 0.05 of the best after admission.

Refusal breaks the run of proposals and leaves the optimizer, private values and centers alone. A separate visual reader selects the closest committed center from observed frames. It can always make a forecast.

## Static test on training windows

The first look at the distributions motivated the rule. These data are exploratory and reuse recordings. Each line below compares complete single-world windows against the **unchanging** opening bank. Old windows come from vm-00309. E uses the full vm-00318 recording, separately from the 6k online test.

| World | Median similarity | Fixed admitted | Radius admitted | Total |
| --- | ---: | ---: | ---: | ---: |
| A | 0.7620 | 17,616 | 17,616 | 17,616 |
| D | 0.9690 | 17,579 | 17,579 | 17,579 |
| Discs | 0.8889 | 7,497 | 7,497 | 7,504 |
| E | 0.6964 | 47,942 | 0 | 47,969 |

D's lowest compatible similarity was 0.9477. E's highest was 0.8005. Radius cleared the planned admission tests of at least 90% for each old world and at most 1% for E. This measures admission on these examples alone.

## Live result

Fixed declined the first 27 windows, then made 5,973 consecutive proposals to D. It updated D 5,942 times starting at tick 59. Radius refused all 6,000 windows. No values, optimizer state or centers changed.

| Ticks | Fixed D % | Fixed E % | Radius D % | Radius E % |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 6.30 | 88.05 | 6.30 |
| 500 | 5.54 | 6.30 | 88.05 | 6.30 |
| 3,000 | 3.91 | 48.78 | 88.05 | 6.30 |
| 6,000 | 3.75 | 87.91 | 88.05 | 6.30 |

At 6k Radius held 86.96% A, 84.75% paired A+D and 60.84% food. Forced and visual D remained at their opening value. Radius met all refusal criteria, including the 1% write cap. It failed the 80% E requirement. Fixed met the E requirement and lost D. E is a new transition rule that always disagrees with D at +7 on the matched boards. Each individual letter score uses 14,336 positions. Paired A+D uses the 13,349 conflicts.

## Limits and verification

A mean can be a demanding threshold. The old D center includes many prior transitions, and fresh centers may be much tighter. We have not established the separation on a different stream or for a new slot. The first 1,000 ticks were independently replayed, the complete writer and clocks reconstructed, and the scored predictions and static diagnostic checked. All 142 tests passed. The closed exam stayed sealed.

To reproduce from this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00309, vm-00317 and vm-00318 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00323` matched the source manifest and passed 142 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Add a spare using the same adaptive cutoff and check whether it can keep learning after the first 32 accepted keys.
