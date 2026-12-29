# F221 · Separate absolute position from additional history

**Negative** · [Plan](../tasks/00209-name-place.md)
· [Code](../dev/name_place.py) · [Tests](../dev/test_name_place.py)
· Source `e8ba955d` · `exp/00221`
· [Verified records](/home/user/data/research/llm-fundamentals/exp_00221/001_place/verified.json)

**The position vectors alone moved recall in the opposite
direction.** With a real prefix Dense recovered 107 and 105
far pairs, up from 41 and 42. Giving it just those later position
codes reduced recall to 6 and 8. A gain from added history in
this setup cannot be explained by the absolute code alone.

## Same stories and gaps

Freeze both [F202](../00202-branch-long/README.md) Dense and Key
starts after 100,000 updates. Use FP32 on the RTX 3090 with
8,192 positions and causal right padding. Only change the input.
The original story fits in 2,048 positions.

* **Early** puts the story at position zero with normal sinusoids.
* **Phase** adds 6,144 to every position code. The story still
  starts at the first attention slot, with exactly the same history.
* **Late** prepends 6,144 ordinary bytes from [F217](../00217-prompt-shift/README.md).
  The story gets the same position vectors as Phase. It now follows
  real content. Earlier names in that content remain available.

Each row gives the three views in that order. Require the preferred
complete spelling to follow the changed first mention in **both**
versions of each story. There are 128 pairs per gap. Medium has
256–511 intervening bytes and far at least 640. Score from the
preceding logits. Accuracy counts the two versions independently.
Cost is mean bits for the correct complete spelling, lower is better.
Influence is the median change in preference, in bits, signed toward
the matching name and averaged over its two versions.

| Reader | Gap | Pairs | Accuracy | Cost | Influence |
|---|---|---|---|---|---|
| Dense-1461 | medium | 97 / 8 / 121 | 87.9% / 52.7% / 97.3% | 3.70 / 17.74 / 2.46 | 8.400 / 0.727 / 11.908 |
| Dense-1461 | far | 41 / 6 / 107 | 66.0% / 52.0% / 91.8% | 8.38 / 14.64 / 4.92 | 1.345 / 0.229 / 7.748 |
| Dense-1462 | medium | 95 / 16 / 124 | 87.1% / 54.7% / 98.4% | 3.85 / 18.43 / 2.46 | 8.215 / 0.464 / 10.723 |
| Dense-1462 | far | 42 / 8 / 105 | 66.4% / 53.1% / 91.0% | 8.09 / 15.00 / 4.85 | 1.450 / 0.147 / 7.773 |
| Key-1461 | medium | 13 / 3 / 13 | 55.1% / 51.2% / 55.1% | 5.10 / 5.93 / 5.28 | 0.090 / 0.039 / 0.108 |
| Key-1461 | far | 17 / 1 / 7 | 56.6% / 50.4% / 52.7% | 6.80 / 7.78 / 7.11 | 0.385 / 0.015 / 0.073 |
| Key-1462 | medium | 14 / 5 / 14 | 55.5% / 52.0% / 55.5% | 4.99 / 5.44 / 5.38 | 0.606 / 0.223 / 1.097 |
| Key-1462 | far | 10 / 3 / 2 | 53.9% / 51.2% / 50.8% | 6.95 / 7.44 / 7.65 | 0.360 / 0.088 / 0.024 |

## Which pairs changed?

Each contrast gives gains and losses in pairs, followed by the
net percentage point change with a paired 95% interval over
5,000 shared whole-story resamples. The final column counts how
many pairs newly correct in Late versus Early also passed in Phase.

| Reader | Gap | Phase − Early | Late − Phase | Late − Early | Also Phase |
|---|---|---|---|---|---|
| Dense-1461 | medium | +3 −92 · -69.5 [-78.1, -60.2] | +114 −1 · +88.3 [+82.0, +93.8] | +26 −2 · +18.8 [+11.7, +26.6] | 2/26 |
| Dense-1461 | far | +2 −37 · -27.3 [-35.2, -19.5] | +101 −0 · +78.9 [+71.9, +85.9] | +66 −0 · +51.6 [+43.0, +60.2] | 2/66 |
| Dense-1462 | medium | +6 −85 · -61.7 [-71.1, -51.6] | +110 −2 · +84.4 [+76.6, +90.6] | +30 −1 · +22.7 [+14.8, +30.5] | 4/30 |
| Dense-1462 | far | +3 −37 · -26.6 [-35.2, -18.0] | +102 −5 · +75.8 [+66.4, +84.4] | +66 −3 · +49.2 [+39.8, +58.6] | 0/66 |
| Key-1461 | medium | +3 −13 · -7.8 [-14.1, -1.6] | +11 −1 · +7.8 [+3.1, +13.3] | +9 −9 · +0.0 [-6.2, +6.2] | 2/9 |
| Key-1461 | far | +1 −17 · -12.5 [-18.8, -6.2] | +7 −1 · +4.7 [+0.8, +9.4] | +5 −15 · -7.8 [-14.8, -0.8] | 0/5 |
| Key-1462 | medium | +2 −11 · -7.0 [-12.5, -1.6] | +13 −4 · +7.0 [+0.8, +13.3] | +11 −11 · +0.0 [-7.0, +7.0] | 0/11 |
| Key-1462 | far | +1 −8 · -5.5 [-10.2, -0.8] | +1 −2 · -0.8 [-3.9, +1.6] | +0 −8 · -6.2 [-10.9, -2.3] | 0/0 |

Dense far must first reach 80 pairs in Late and gain 20 over
Early on both starts. To explain the change with position alone,
Phase must recover at least 80% of each gain with a positive
lower confidence bound. The secondary check asks if Key reaches
80% of Late Dense on each gap and each start.

Both Dense starts qualified. The real prefix gained 66 and 63
far pairs while shifting the codes alone lost 35 and 34. On both
starts, Dense also assigned much lower probability to the correct
name with just the later codes. Beginning a sequence with a late
code breaks the normal relationship between position and how much
history is available. This unusual input can itself do harm.
Key missed the secondary check in all four comparisons. Late
placement did little for its medium names and hurt the far ones.

Late minus Phase combines history, attention geometry and the
number of competitors. This order of interventions cannot separate
them or exclude interactions. These are reused open probes and
the original shift was chosen after observing other readers.
Ranking two alternatives does not measure generation. [F224](../00224-last-retry/README.md)
tests whether a request can restore details at this placement.

## Checks and reproduction

Rebuilt F217 input bytes independently. Checked the position
vectors, explicit embedding injection and suffix edits at every
candidate letter on pilots in both gaps and initial classes.
Reloaded and rescored all candidate spellings with a separate
implementation to within 0.000001 bits. F202 medium replication
on the same card had a maximum discrepancy of 0
bits. On the other card the largest mean absolute difference
was 0 bits.
Across these checks 0 paired decisions changed.
Six focused tests and the shared suite passed. Closed exam sealed.

From this directory with the archived inputs, original report
cache and PCI device 0 on the 3090, run

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight run verify
```
