# F00087 · Does the same alarm catch smaller spelling conflicts?

**Complete · Failed at both cutoffs · 2026-12-27** · [Plan](../tasks/00074-smaller-shifts.md) · [Code](../dev/smaller_shifts.py) · [Makefile](Makefile)

[Inspect each alert and update](/home/user/data/research/llm-fundamentals/exp_00087/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00087/summary.json)

**The alarm missed serious forgetting in both training orders.** With i and
o exchanged, the pair improved by 0.857 and 0.841 bits per character on
the new stories. Its cost on earlier stories rose by 0.269 and 0.232.
The alarm stayed silent for all 512 updates. With n and t exchanged it
did give an early warning, at excerpt six in both orders.

Across the six new exchanges and two orders, we required every damaging
change to trigger by excerpt 16 and every other change to stay quiet.

| Damage above | Early hits | Late warnings | Misses | False alarms | Correctly quiet | Decision |
|---|---:|---:|---:|---:|---:|---|
| 0.03 bits per character | 2 of 10 | 0 | 8 | 0 | 2 of 2 | Fail |
| 0.15 bits per character | 2 of 4 | 0 | 2 | 0 | 8 of 8 | Fail |

The controls were already known when we chose the alarm. We scored
them separately. Ordinary H stayed quiet in both orders and a↔e
triggered twice at six. Both were correct at each cutoff.

## One letter exchange per continuation

SG learned Shakespeare (S), then GPT-4 TinyStories (G). GS reversed
the order. Start every case from its [F00064](../00064-local-split/README.md)
Winner pair after 32 return visits. Both 562,176-parameter Transformers
resume the same weights, AdamW states and update clocks each time.

Use the first 512 excerpts of [F00068](../00068-third-text/README.md)'s
third source H, GPT-3.5 TinyStories. All cases share the same order,
permutation 2703. An excerpt contains one context character and 128
targets. Exchange two lowercase letters everywhere in the excerpt and
the new test. Keep the earlier open tests in their original spelling.
The ordinary H control uses the archived 512 endpoint. The a/e control
must exactly match [F00074](../00074-swapped-vowels/README.md) in both
orders before trying the six other exchanges.

Use [the original Winner loop](../dev/third_text.py). Both models
forecast before each update. The model with lower completed excerpt
loss learns at 0.0001. A causal filter combines next-character
probabilities using earlier errors. The script knows the spelling
only to generate the data. Neither model gets an ID, replay or a new
branch. The alarm has no influence on the update or on prediction.

The [F00081 gate](../dev/branch_gate.py) starts from the first paired
forecast in F00064. Process all 8,176 original observations, including
the returns, without resetting. There was no alert. The gate keeps
only the most recent 132 losses plus counts and the first alert.
Each observation is the smaller of the two pre-update mean losses in
bits per character. A high window means the average of the latest four
observations exceeds the mean of the immediately preceding 128 by more
than both 0.10 and three population standard deviations. Four consecutive
high windows confirm an alert. Overlapping windows share observations.

## How to read the scores

Damage is the largest increase in the pair's cost on the four old
passages after 512 updates. Apply the strict 0.03 retention and 0.15
stop cutoffs separately. A damaging change needs an alert by excerpt
16 to count as a hit. Alerts at 17–512 are late. Silence is a miss.
At or below each cutoff, silence is correct and any alert is false.
Neither cutoff changes the alarm.

Longest counts consecutive high windows. Peak margin is the largest
recent average minus its threshold over all 512 excerpts. Changed
targets exclude the 512 context characters. A dash means no alert.

| H spelling | Order | Changed targets | First | Longest | Peak margin | Worst damage | At 0.03 | At 0.15 |
|---|---|---:|---:|---:|---:|---:|---|---|
| Plain | SG | 0 | — | 0 | -0.38449 | +0.02924 | Quiet | Quiet |
| Plain | GS | 0 | — | 0 | -0.44449 | +0.02004 | Quiet | Quiet |
| a↔e | SG | 10,737 | 6 | 9 | +0.77183 | +0.49628 | Hit | Hit |
| a↔e | GS | 10,737 | 6 | 9 | +0.73676 | +0.39969 | Hit | Hit |
| i↔o | SG | 6,914 | — | 1 | +0.01214 | +0.26891 | Miss | Miss |
| i↔o | GS | 6,914 | — | 0 | -0.17172 | +0.23234 | Miss | Miss |
| n↔t | SG | 7,960 | 6 | 5 | +0.52254 | +0.40898 | Hit | Hit |
| n↔t | GS | 7,960 | 6 | 5 | +0.36622 | +0.32221 | Hit | Hit |
| b↔p | SG | 1,871 | — | 0 | -0.37490 | +0.06102 | Miss | Quiet |
| b↔p | GS | 1,871 | — | 0 | -0.46861 | +0.05199 | Miss | Quiet |
| m↔w | SG | 3,254 | — | 0 | -0.29818 | +0.12249 | Miss | Quiet |
| m↔w | GS | 3,254 | — | 0 | -0.41035 | +0.10982 | Miss | Quiet |
| c↔k | SG | 1,583 | — | 0 | -0.27220 | +0.08274 | Miss | Quiet |
| c↔k | GS | 1,583 | — | 0 | -0.38690 | +0.07264 | Miss | Quiet |
| q↔z | SG | 66 | — | 0 | -0.39600 | +0.02904 | Quiet | Quiet |
| q↔z | GS | 66 | — | 0 | -0.45322 | +0.02010 | Quiet | Quiet |

## Why i↔o escaped

At excerpt four in SG the alarm used the same threshold of 2.99898
for both i↔o and n↔t. The first four observations averaged 3.01112
for i↔o and 3.52152 for n↔t. At five, i↔o fell to 2.86768 and the
threshold had risen to 3.04454. That ended the only high window in
512 excerpts. For n↔t the windows ending at 3 through 7 all ran high
and the fourth confirmed the alert.

In GS even the highest i↔o window fell short by 0.17172. **Shortening
the confirmation period alone cannot catch that miss.** Of the eight
misses at 0.03, seven never crossed the threshold even once. A quiet
alarm therefore offers little assurance that continued updates will
preserve a familiar skill.

The exchanges changed 10.55% of targets for i↔o and 12.15% for n↔t.
Counting changed characters alone also misses something. Swapping c
and k changed fewer characters than swapping b and p but damaged
earlier stories more in both orders.

## What changed during learning

The two S columns and two G columns give the change in cost in bits
per character on each original and later open passage. Positive values
mean worse predictions. Story updates count how many of
the 512 updates went to the model initially better on Old G (Live
in SG and Saved in GS). The other model got the remainder. Online is the mean cost of the pair's predictions before
updates. H gain is the reduction on the matched new test, so positive
values there mean improvement.

| H spelling | Order | Old S | Later S | Old G | Later G | Story updates | Online | H gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | SG | +0.00065 | -0.00010 | +0.02924 | +0.02259 | 512 | 1.97601 | +0.06731 |
| Plain | GS | -0.00106 | -0.00132 | +0.02004 | +0.00984 | 508 | 1.95067 | +0.06647 |
| a↔e | SG | -0.00578 | -0.00006 | +0.46912 | +0.49628 | 501 | 2.47365 | +1.37473 |
| a↔e | GS | -0.00493 | -0.00156 | +0.36599 | +0.39969 | 510 | 2.42315 | +1.41806 |
| i↔o | SG | +0.00714 | +0.00549 | +0.26063 | +0.26891 | 510 | 2.32795 | +0.85695 |
| i↔o | GS | -0.00046 | +0.00079 | +0.21580 | +0.23234 | 512 | 2.27544 | +0.84109 |
| n↔t | SG | +0.00895 | +0.00729 | +0.37370 | +0.40898 | 512 | 2.31824 | +1.25244 |
| n↔t | GS | +0.00330 | +0.00221 | +0.29236 | +0.32221 | 512 | 2.29280 | +1.21153 |
| b↔p | SG | +0.00133 | +0.00070 | +0.06102 | +0.05465 | 511 | 2.06121 | +0.21268 |
| b↔p | GS | +0.00050 | +0.00007 | +0.05199 | +0.04270 | 511 | 2.03387 | +0.18121 |
| m↔w | SG | +0.00212 | +0.00218 | +0.11677 | +0.12249 | 512 | 2.16176 | +0.44996 |
| m↔w | GS | -0.00031 | -0.00035 | +0.10397 | +0.10982 | 510 | 2.12205 | +0.42045 |
| c↔k | SG | -0.00304 | +0.00131 | +0.08274 | +0.07975 | 512 | 2.13090 | +0.30140 |
| c↔k | GS | -0.00309 | -0.00051 | +0.07264 | +0.06729 | 512 | 2.08822 | +0.28727 |
| q↔z | SG | +0.00086 | -0.00014 | +0.02904 | +0.02117 | 512 | 1.98760 | +0.07051 |
| q↔z | GS | -0.00115 | -0.00161 | +0.02010 | +0.01020 | 508 | 1.95959 | +0.06808 |

In all twelve stress cases the story learner took 508–512 updates.
Every worst loss was on one of the G passages. The largest S increase
was 0.00895. All matched H tests improved, including q↔z where just
66 targets changed and the cost on earlier stories stayed close to
ordinary H.

## Scope

These are artificial spelling conflicts with one seed (2701), one
excerpt order and paired starting states. The two orders reuse the
same material. Neither false-alarm count estimates a population rate.
In particular, ordinary H in SG was only 0.00076 below the stricter
cutoff at 512. Damage is an endpoint measurement relative to the
starting pair. We cannot say when forgetting began or whether
opening a new branch on an alert would have helped. The closed exam
remained sealed.

## Reproduce and inspect

From this directory, use the existing language environment, text data
and F00064, F00068 and F00074 archives. The default output path contains
the results. For a fresh GPU run choose an empty output directory.

```sh
make test audit
out=$(mktemp -d)
make run OUT="$out"
make verify OUT="$out"
make page audit OUT="$out"
```

The GPU run used PyTorch 2.10.0+cu128 on an RTX 3090. All 14 trained
continuations repeated exactly from the original pair, including
scores, choices, model weights and optimizer state. The two plain H
traces come from the first 512 rows of F00068. The a↔e control matched
the complete F00074 Winner states and traces at 512 before the other
exchanges ran.

All 24 [tests](../dev/test_smaller_shifts.py) across the new and
upstream suites passed. A separate [CPU check](../dev/verify_smaller_shifts.py)
reconstructed the [input permutation and exchanges](../dev/smaller_shifts_inputs.py),
checked reversibility and ruled out shared 128-character spans across
the changed train and test splits. It verified all 16 traces, 14
checkpoints, 64 old cost changes, both decisions and the 32 archive
checksums. Recomputing the margins differed by at most 1.33 × 10⁻¹⁵.

The [offline viewer](../dev/smaller_shifts.html.in) embeds the measured
traces. Choose a row, then use **Peak** or **First alert** and step
through the excerpts. We checked six browser widths from 320 to 1,150
pixels, all 8,192 displayed readings and both sets of 16 classifications.
