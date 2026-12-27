# F00037 · Which skill gets the spare slot?

**Complete · 2026-12-27** · [Plan](../tasks/00024-second-visit.md) · [Code](../dev/second_visit.py) · [Tests](../dev/test_second_visit.py) · [Makefile](Makefile)

**Neither direction passed.** Replacing the saved model helped the first few predictions
on the second return. It also threw away the very model that was needed on the first
return. Even knowing the switch time did little to help this particular replacement rule.

[Inspect both visits and the two probes](/home/user/data/research/llm-fundamentals/exp_00037/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00037/summary.json)

## Design

S is normalized Shakespeare. G is the GPT-4 subset of TinyStories. We resumed both
[F00034](../00034-blocks/README.md) endpoints with AdamW, and brought along the
[F00036](../00036-average-on-alarm/README.md) saved copy of the first skill. We warmed
a new halfway-in-32-updates average during 173 more updates on the second source.
Then the first returned for 257 updates, and the second for 317. Controls stayed
on the second source. Each update scored 16 shuffled excerpts of 128 targets before
learning. The trainer continued the per-source permutations. The small texts have
made several passes through training, so these live scores include familiar excerpts.

Every policy saw identical predictions from the live learner. **Keep** also used
the same stored copy throughout. **Replace** overwrote that copy with the current
average after each adjusted alarm. A fresh detector window followed each write.
**Informed** overwrote it with the average just before each actual return, using
privileged timing. Each pair continuously mixed next-byte probabilities by past
prediction error. The two candidate policies received no change markers.

## Live scores

Lower bits per byte are better. Each row covers the same examples for all four
policies. The first eight updates contain 16,384 next-byte targets.

| Return order | Period | Live | Keep | Replace | Informed |
|---|---|---:|---:|---:|---:|
| S then G | First 8 on S | 2.8816 | 2.1393 | 2.7648 | 2.8685 |
| S then G | First 8 on G | 2.0314 | 2.0368 | 1.4232 | 2.0080 |
| S then G | Both returns | 1.8678 | 1.8021 | 1.7860 | 1.8690 |
| G then S | First 8 on G | 2.3051 | 1.5947 | 1.9802 | 2.2897 |
| G then S | First 8 on S | 2.4531 | 2.4577 | 2.2825 | 2.4229 |
| G then S | Both returns | 1.9077 | 1.8283 | 1.9021 | 1.9084 |

In S then G, the detector wrote on update 174 and missed the second return at
431. In G then S, it wrote on 176 and 432. Neither control fired. The early
benefits of 0.6135 and 0.1751 on return two cleared the 0.03 minimum. G then S
lost 0.0738 overall relative to keeping the first copy.

## Held-out memory

At the end of S then G, Shakespeare scored 3.0834 with replacement, compared with
2.4532 with informed timing and 2.5004 with the original memory. The missed write
cost 0.6302 relative to informed timing, well beyond the 0.03 limit. In G then S,
the largest corresponding cost across both endpoints and both sources was 0.000032.
Each separate 65,536-target probe started with neutral probabilities.

The detector can miss changes. There is also a separate problem even if it fires.
Saving a copy of the skill just left can leave two versions of that skill and no
good predictor for the current input. A cleaner test is to keep both models and
let the better predictor take the next update. That costs a second optimizer.

## Checks

Run `make test run verify page OUT=/tmp/returns37` with the F00034 and F00036
archives. All 17 tests passed. Verification repeats training, compares all recorded
losses, final model and average tensors, held-out scores and decisions. It also
recounts the alarms with independent rolling windows. This is one seed, two
training orders and a short return schedule. It tests prediction and selective
retention on these texts. It does not test open-ended generation.
