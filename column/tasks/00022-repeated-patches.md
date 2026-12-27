# 00022 · Can repeated evidence tell us when to forgive a conflict?

**2026-12-27** · [Column 31](../00031-repeated-patches/README.md)

[Column 29](../00029-error-reserve/README.md) recovered quickly from
a broken shortcut. A flipped report on scene 43 also displaced a useful
pair. [Column 30](../00030-first-conflict/README.md) protected every pair
against one early contradiction. This reduced the earlier loss but
increased errors on 15 of 16 streams against the original Reserve.

Only 64 of 7,138 early conflicts in Full were on receivers that had
seen each of the four patches twice. The useful E/F pair at scene 43
was one of them. The lone early conflict on a true A/B pair was not.
This threshold deliberately uses the known results and may fail to
generalize. Reserve fresh seeds for a separate check.

## One exception to a local update

Compare Votes and Reserve from Column 29 with **Supported**. Supported
starts at zero and uses Reserve's ordinary updates. Each receiver stores
the lifetime counts of reported zeros and ones for input patches 00, 01,
10 and 11. Let m be the minimum contradictions with any of the ten
Boolean functions that depend on both inputs. Each local observation
adds one to the balance when m stays fixed and subtracts 16 when m
rises. Clamp to [−16, 16]. Idle pairs keep their balances.

Apply only the following exception. When m first rises from 0 to 1,
check how often **each patch had been observed before this update**.
If all four had appeared at least twice, floor the new balance at zero.
Exclude the current observation. Never apply the exception to any later
conflict. Do not reset the truth table or add prior votes. A first
conflict after at least 16 earlier observations already lands at zero.
Count only drops that would have been negative as effective protections.
This uses only the existing counts with no new persistent state.

Votes uses strict majority answers with a direction's fallback vote for
unknown or tied entries. Every method retires a pair when
`m >= 3 + floor(n / 32)` after n observations. Reserve and Supported
prefer live pairs with nonnegative balances. Cues prefer more directions
with these ready pairs, then more directions with a ready complete
rule, before Votes' counts of viable and complete directions. Reverse
lexical order breaks ties. Keep [Column 29](../dev/error_reserve.py)
unchanged in every other respect. Parameters were chosen knowing the
roughly 1% noise level.

The leading cue answers and a rotating rival receives a trial. In the
observed direction each may request four two-bit messages. At most eight
requests per scene among 225 possible cue and pair choices. A single
external bit reports correctness after each prediction. Only queried
receivers learn. No validation labels, replay, phase information, hidden
inputs or task identifiers.

## Matched cases

Six markers appear in varying orders with gaps. Six independent fair
bits are visible. A before B calls for AND of 1 and 2. B before A calls
for NAND of 3 and 4. Repeat with an independent hidden bit replacing
input 2 in the target. E/F agrees with A/B with probability 7/8 on
the ordinary stream or perfectly on the shortcut through scene 1,280.
The last 512 orders are uniform. Cross each seed with both visibility
conditions and zero or 18 flips from
`Random(25000 + seed).sample(range(1, 1793), 18)`. Use matched scenes
and flips. Reproduce every admitted known Votes and Reserve record
from Column 29. Full remains the earlier reference.

Record deployed errors before learning, total and last 512, cue switches,
warnings, restorations, lost true pairs, costs and when A/B becomes
the only viable cue. Record first contradictions, prior counts per
patch, effective protections and whether these occurred on a correct
A/B pair, the temporarily useful E/F pair or others. Separate corrupted
feedback from true contradictions. Find the first divergence from
Reserve. Inspect the failure on scene 43 and any later failure if the
perfect shortcut stage is reached.

Measure shift leader, A/B spatial choices, first warning on the answering
pair, first change away from the shift leader, first A/B answer and the
first completed update after which A/B and the correct complete visible
tables remain selected with any hidden direction empty. Recovery is this
last measure minus 1,280 with a minimum of zero. Missing stability misses
the deadline. Keep clean exhaustive tests at 128, 512, 1,280, 1,288,
1,312, 1,408 and 1,792 updates. Test all 720 longer-gap marker orders,
all 64 visible rows and both hidden values when applicable.

## Gates and stopping

Keep [Column 30's gates](00021-first-conflict.md). Judge Supported
against Votes and measure the direct effect against Reserve. At every
gate require the stated budget, survival of each true pair and no
more than 53 extra true mistakes against Votes in any run. Only A/B
may survive at the end. Require one correct pair and 100% clean
accuracy in each visible direction, zero surviving pairs and exactly
75% on the hidden one.

1. **Ordinary, seeds 0 and 1.** Require all eight comparisons above and
   zero final 512 errors in every fully visible run.
2. **Perfect shortcut, seeds 0 and 1.** Require recovery within **32
   updates** in all eight cases. Require no cue changes in the final
   64 scenes before the shift in visible runs. Require strictly fewer
   last 512 mistakes than Votes in aggregate at each dose across its
   four cases. At each dose require at least one visible case starting
   the shift on E/F in both learners with strictly faster recovery by
   Supported. Report other starts separately.
3. **Held-out ordinary, seeds 2 and 3.** Repeat gate 1 on these seeds.
4. **Held-out perfect shortcut, seeds 2 and 3.** Repeat gate 2 on
   these seeds.

Do not generate or inspect a stage until all previous gates pass.
Keep held-out results separate. Stop at a failure. No new thresholds,
rerolls or additional conditions. Retain negative and inconclusive
findings. Use CPU only, repeat the run, independently reconstruct the
evidence, choices and decisions, verify checksums and archive an
interactive self-contained viewer.
