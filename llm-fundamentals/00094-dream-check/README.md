# F00094 · Can a learner supply its own retention test?

**Complete · Narrow check passed, both replacement tests failed · 2026-12-27** · [Plan](../tasks/00081-dream-check.md) · [Code](../dev/dream_check.py) · [Independent check](../dev/verify_dream_check.py) · [Makefile](Makefile)

**Earlier learners generated passages that revealed all eight large
losses in both draws.** At the 0.15 limit they also raised one and
three false alarms. At 0.03 they flagged every path. I would test
this signal during a temporary split. It overestimates forgetting
too often to replace the earlier open tests.

[Read the generated passages](/home/user/data/research/llm-fundamentals/exp_00094/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00094/summary.json)

## What the old pair can tell us

A bad forecast on incoming text can mean either a new rule or a
familiar difficult passage, as [F00093](../00093-accumulated-error/README.md)
showed. Here we measure a different quantity. Has continuing to
learn made the older models' own sequences less probable?

Use the final Winner pairs from F00064 and F00067, seeds 2701 and
2841, each trained in both orders. SG means Shakespeare then GPT-4
TinyStories. GS reverses this. Use the two-model endpoints after
512 further updates on GPT-3.5 TinyStories with ordinary spelling
or a pair of letters exchanged. Take the seven exchanges from
[F00087](../00087-smaller-shifts/README.md) and the plain and a/e
controls from [F00085](../00085-second-window/README.md). The two
ordinary 2701 endpoints lacked 512-update weights. We removed these
before implementation, leaving 18 available comparisons.

Each older Transformer samples 64 independent rows of 128 characters
starting from a space. Temperature is one, with the 27 allowed symbols
renormalized for sampling. Repeat with seeds 2915 and 2916, sharing
the same table of uniform draws across the learners and starts for
each seed. Both the earlier and later pair predict those exact rows
with their original 256-way distributions. The context starts fresh
on each row. The prediction filter starts at even odds per generator
and carries earlier results through all rows, switching with probability
1/256 per character. No training, stored examples or open text needed.

For each generator subtract the earlier routed loss from the later
one. Take the larger of the two increases. Compare this estimate
against the archived largest increase on the four earlier open tests.
The earlier test scores never enter generation or forecasting.

## Results after 512 updates

Bits per character. Higher means more damage. Draws A and B use
2915 and 2916 respectively. Each row changes the spelling of the
incoming text only. All generated tests use the earlier learners.

| Start | Change | Measured | Draw A | Draw B |
| --- | --- | ---: | ---: | ---: |
| 2701 SG | a↔e | 0.49628 | 0.51658 | 0.51383 |
| 2701 SG | i↔o | 0.26891 | 0.32057 | 0.31654 |
| 2701 SG | n↔t | 0.40898 | 0.42742 | 0.43260 |
| 2701 SG | b↔p | 0.06102 | 0.11177 | 0.13362 |
| 2701 SG | m↔w | 0.12249 | 0.17160 | 0.17395 |
| 2701 SG | c↔k | 0.08274 | 0.12671 | 0.15785 |
| 2701 SG | q↔z | 0.02904 | 0.07874 | 0.09950 |
| 2701 GS | a↔e | 0.39969 | 0.47482 | 0.46407 |
| 2701 GS | i↔o | 0.23234 | 0.28200 | 0.28950 |
| 2701 GS | n↔t | 0.32221 | 0.38714 | 0.39039 |
| 2701 GS | b↔p | 0.05199 | 0.09226 | 0.08429 |
| 2701 GS | m↔w | 0.10982 | 0.13097 | 0.15196 |
| 2701 GS | c↔k | 0.07264 | 0.10140 | 0.10853 |
| 2701 GS | q↔z | 0.02010 | 0.05481 | 0.05674 |
| 2841 SG | Ordinary | 0.03368 | 0.09311 | 0.08934 |
| 2841 SG | a↔e | 0.33607 | 0.53712 | 0.57696 |
| 2841 GS | Ordinary | 0.01778 | 0.05258 | 0.05411 |
| 2841 GS | a↔e | 0.47626 | 0.56109 | 0.55161 |

At **0.15**, the generated tests caught i↔o and n↔t in both orders
and left both available ordinary cases quiet. They also flagged
all four a↔e paths. The m↔w SG case was a false alarm in both draws.
Draw B also incorrectly flagged c↔k SG and m↔w GS. The two draws
agreed on 16 of 18 decisions.

At **0.03**, 15 paths crossed on the real tests and every generated
test fired. The two q↔z cases and ordinary 2841 GS were false alarms.
The estimates exceeded the measured increase on every path in both
draws. The model's own samples measure changes in its expectations.
An older prediction can change even when actual earlier text remains
predictable.

## Verification and limits

Use `make test run verify page` with the four earlier archives. Six
tests passed. Scoring an unchanged pair twice gave identical losses.
A full repeat reproduced the samples, raw losses, summary and final
viewer byte for byte. The CPU audit checked 720,896 mixture forecasts,
67,584 individual token losses and 72 classifications. The maximum
mean discrepancy was below 5 × 10⁻¹⁶ bits. Browser checks covered all
1,024 generated passages.

This test requires access to older weights or their sampled outputs.
It does not require a log of the original experience. It measures
damage at an endpoint with known earlier conflicts. It cannot tell us
yet how early a warning would arrive, whether training from generated
text helps, or whether a saved model is worth keeping. Two draws use
the same weights. Only two ordinary continuations were available.
