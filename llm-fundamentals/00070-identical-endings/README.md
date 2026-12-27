# F00070 · Can past errors disambiguate identical inputs?

**Complete · 2026-12-27** · [Plan](../tasks/00057-identical-endings.md) · [Code](../dev/identical_endings.py) · [Independent checks](../dev/check_identical_endings.py) · [Reproduce](Makefile)

**Yes, given enough time on each source.** With 20,000 Transformers per
snapshot and 256 characters per visit, the filter saved 0.09333–0.09362
bits per character over equal weights. On 283 identical histories with
conflicting training answers, it saved 0.05859–0.07294. Both starts passed.
At **32 characters per visit**, the same filter made these conflicts worse.

[Replay real examples and change the blend](/home/user/data/research/llm-fundamentals/exp_00070/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00070/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00070/audit.json)

## Did it restore the spelling?

In [F00062](../00062-private-transformers/README.md), the same model
received `·neighbo` from both sources. The dot marks a space. Its
Shakespeare training examples always continued with **u**, 17 per pass.
Stories always continued with **r**, 12 per pass. The model's probability
of **u** fell from 93.15% to 0.53% as it learned stories.

We kept both versions. On the Shakespeare-first 256 stream, the filter
gave the earlier snapshot 92.19% of the weight **before seeing the next
letter**. That put 85.91% on **u**, versus 46.84% with equal weights.
The exact history never occurred in the open story probe, so this example
tests only the Shakespeare side. It is outside the matched comparison.

The viewer opens on the first matched conflict, `s·the·li`. After
earlier Shakespeare text the filter assigned G4 32.49%. After story
text it assigned G4 93.80%. The model ID and visible eight characters
were identical. For Shakespeare, the probability of the observed
**k** rose from 16.74% under equal mixing to 22.35%. For stories, the
probability of **t** rose from 34.37% to 61.14%. The **k** had never
followed this exact history in either training source.

A second matched example shows a failure. At `me·leave`, Shakespeare
continued with a space and stories with **s**. The filter favored the earlier model both times.
The space received 94.55%, but **s** received only 7.09%. These
examples use the larger bank and the Shakespeare-first 256 stream.

## What the predictor can see

**S4** froze after four passes of Tiny Shakespeare (S). **G4** continued
from there through four passes of GPT-4 TinyStories (G). Both checkpoints
remain frozen throughout this test. On each step the final four of the
eight observed characters select the same private Transformer ID in both
banks. The two probability distributions can differ because their weights
come from different times.

* **Equal** mixes the two distributions with fixed 50% weights.
* **Filter** starts with equal weights, predicts and then observes the
  answer. It multiplies each weight by that model's probability of the
  observed character, normalizes and applies a 1/256 probability of
  changing snapshots before the next character. This is
  [F00025](../00025-two-paths/README.md)'s causal rule.
* **Hard** uses only the more heavily weighted forecast for the answer,
  with ties going to S4. Both forecasts still provide the evidence.
* **Labeled** takes S4 on Shakespeare and G4 on stories. It receives the
  hidden label for comparison. It is possible to outperform this rule by
  combining forecasts even within one source.

We alternated consecutive blocks from the first 65,536 characters of
each F00062 open probe. Each order scores 131,064 positions. Only the
first eight characters of the whole stream warm up the models. At a
switch the input crosses sources naturally. There are no resets, labels
or switch markers in any of the deployed predictors. Only the running
mixture weight carries evidence further back than eight characters.

## Whole-stream losses

Lower bits per character are better. **First** identifies the first
source. Each bank size counts the Transformers per snapshot.

| Bank | Visit | First | S4 | G4 | Equal | Hard | Filter | Labeled |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 256 | S | 2.66949 | 2.47550 | 2.19958 | 2.16683 | 2.10596 | 2.10621 |
| 20,000 | 256 | G | 2.67061 | 2.47543 | 2.19988 | 2.16724 | 2.10656 | 2.10703 |
| 20,000 | 32 | S | 3.08244 | 3.04900 | 2.67214 | 2.83540 | 2.69550 | 2.63851 |
| 20,000 | 32 | G | 3.08834 | 3.04846 | 2.67484 | 2.83732 | 2.69810 | 2.64071 |
| 200 | 256 | S | 2.76363 | 2.67170 | 2.32097 | 2.31010 | 2.24654 | 2.25631 |
| 200 | 256 | G | 2.76569 | 2.67412 | 2.32330 | 2.31319 | 2.24914 | 2.25791 |
| 200 | 32 | S | 3.03313 | 3.03895 | 2.62469 | 2.78518 | 2.66087 | 2.61630 |
| 200 | 32 | G | 3.03981 | 3.04371 | 2.63207 | 2.79272 | 2.66821 | 2.62465 |

With 20,000 and 256-character visits, the filter had to save 0.02
against both the better single and the equal mixture in each order.
It saved 0.36954 and 0.36887 against the better single, G4. The gain
against Equal was larger on stories than on Shakespeare. No mixture
weight was fitted to the probe.

## The same eight characters

We used only histories followed by at least one training answer on each
source. For a **conflict**, the two training answer sets were disjoint.
For the **control**, both sets were identical. In either case the eight
characters and target had to belong to the same block and that history
had to occur in both open texts. We kept all following answers, even if
they differed from training. Neither the groups nor the labels feed back
into prediction.

For each history we averaged all occurrences per source. We gave each
source half the weight and averaged those results equally over histories.
The first three score columns below are for conflicts. **Saved** means
Equal minus Filter, so positive favors the filter.

| Bank | Visit | First | Conflicts | Equal | Hard | Filter | Saved | Control saved |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 256 | S | 283 | 2.96635 | 3.01304 | 2.90776 | +0.05859 | +0.00159 |
| 20,000 | 256 | G | 283 | 2.96635 | 3.00296 | 2.89342 | +0.07294 | +0.00073 |
| 20,000 | 32 | S | 176 | 3.01171 | 3.33551 | 3.11500 | -0.10330 | −0.000004 |
| 20,000 | 32 | G | 176 | 3.01171 | 3.30519 | 3.11714 | -0.10543 | -0.00077 |
| 200 | 256 | S | 283 | 3.19694 | 3.32472 | 3.20149 | -0.00455 | -0.00393 |
| 200 | 256 | G | 283 | 3.19694 | 3.33187 | 3.20561 | -0.00867 | -0.00453 |
| 200 | 32 | S | 176 | 3.22463 | 3.54993 | 3.38030 | -0.15567 | -0.01233 |
| 200 | 32 | G | 176 | 3.22463 | 3.52721 | 3.36807 | -0.14344 | -0.00693 |

The 256 streams had 283 conflicts covering 362 Shakespeare and 439 story
positions, and 694 controls covering 1,259 and 2,083. The 32 streams had
176 conflicts covering 211 and 258, and 515 controls covering 865 and
1,383. The primary comparison required at least 20 distinct conflicts
and a saving of 0.05 on them in each order. The smaller bank improved
whole-stream loss on long visits but missed this conflict benchmark.
Hard choice also lost to Equal on the conflicts in every condition.

In an exploratory recount of the two primary orders, the filter improved
171 and 174 of the 283 histories. Removing the single largest gain in each
order still left savings of 0.05550 and 0.06990. These repeated histories
come from the same two texts, so the starts are dependent.

### Results by source

The first pair of scores gives the Filter loss on each source. Remaining
columns show savings against Equal, first over all targets in each source
and then on the matched conflicts.

| Bank | Visit | First | S loss | G loss | S saved | G saved | S conflict saved | G conflict saved |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 256 | S | 2.59794 | 1.61404 | +0.02075 | +0.16648 | +0.04468 | +0.07251 |
| 20,000 | 256 | G | 2.59915 | 1.61391 | +0.02119 | +0.16547 | +0.07191 | +0.07397 |
| 20,000 | 32 | S | 3.13768 | 2.25337 | -0.08873 | +0.04199 | -0.11470 | -0.09189 |
| 20,000 | 32 | G | 3.14205 | 2.25409 | -0.08848 | +0.04198 | -0.12961 | -0.08126 |
| 200 | 256 | S | 2.70322 | 1.78992 | +0.01399 | +0.13486 | -0.06181 | +0.05271 |
| 200 | 256 | G | 2.70557 | 1.79265 | +0.01460 | +0.13373 | -0.05752 | +0.04018 |
| 200 | 32 | S | 3.07363 | 2.24816 | -0.08905 | +0.01669 | -0.18688 | -0.12445 |
| 200 | 32 | G | 3.07911 | 2.25726 | -0.08927 | +0.01700 | -0.19380 | -0.09308 |

## Why short visits hurt

For 20,000 on the Shakespeare-first 256 stream, the mean weight on G4
was 11.00% at the first story target. It rose to 61.15% after 8–15
characters and 86.67% after 16–31. On the first target back in Shakespeare
it was still 90.55%. The filter needs evidence from new answers. With
32-character visits the initial eight targets account for a quarter of
each visit. With 256 they account for only 3.125%.

Savings below compare Filter with Equal after actual source changes,
excluding the initial block. Long streams contain 511 changes and short
streams 4,095.

| Bank | Visit | First | Saved on first 8 | Saved later |
| ---: | ---: | --- | ---: | ---: |
| 20,000 | 256 | S | -0.29908 | +0.10637 |
| 20,000 | 256 | G | -0.30150 | +0.10569 |
| 20,000 | 32 | S | -0.28350 | +0.06331 |
| 20,000 | 32 | G | -0.28770 | +0.06479 |
| 200 | 256 | S | -0.27542 | +0.08577 |
| 200 | 256 | G | -0.29343 | +0.08560 |
| 200 | 32 | S | -0.29384 | +0.04969 |
| 200 | 32 | G | -0.29121 | +0.04878 |

The loss increase on short visits also appeared in matched conflicts
with completely intact inputs. Changes in the set of eligible histories
and the filter's fixed switching rate limit comparisons across lengths.

## Storage and scope

Each decision with the filter or hard selection requires **two** private
Transformer evaluations. The two 20,000 snapshots store 629,600,000 bytes
of float32 weights, the two 200 snapshots 6,296,000 bytes. Either uses
a shared int64 dispatch table of 4,251,528 bytes, plus temporary work
space and a scalar prior. The selector cannot recreate a missing snapshot.
It changes which saved predictions matter. No training occurred.

These are known sources, one seed and artificial block changes. Fixed
50% mixing is the prespecified constant baseline. We did not test a
fitted constant or a filter retuned for short visits. This result gives
a reason to test how much history to carry across rapid changes.

## Reproduce and verify

Run `make test run verify page OUT=/tmp/F00070` here on CPU with the
F00062 archive under `ROOT`. The archive includes each pair of losses
and the pre-answer G4 weight in stream order. All 16 tests passed.
Both full replays reproduced the recorded results. Pure scores matched
the F00062 GPU results to within 0.000017 bits per target.

The [independent audit](../dev/check_identical_endings.py) reconstructed
the source order and histories from literal text, recomputed the group
means and verified scalar filtering on all 1,048,512 scored positions.
All scalar differences were below 0.000000000001 bits. Full triangular
attention agreed within 0.000004 bits on both snapshots at 664 positions.
All 48 target and future mutations preserved the predictions through the
changed target. Browser checks covered eight conditions, 56 example views
and 280 slider settings at each of three widths.
