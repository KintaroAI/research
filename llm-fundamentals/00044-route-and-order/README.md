# F00044 · Does the large bank depend on a particular order?

**Complete · 2026-12-27** · [Plan](../tasks/00031-route-and-order.md) · [Training](../dev/route_and_order.py) · [Makefile](Makefile)

**20,000 private predictors beat 200 in all four comparisons.** This held
when we reversed the order of the two texts and changed how we assigned
endings to predictors. The larger bank still forgot part of the first text.
Cumulative four-character counts retained more and won on the equal-weight
mean of final scores in every comparison.

[Compare both orders and partitions](/home/user/data/research/llm-fundamentals/exp_00044/comparison.html) · [Summary](/home/user/data/research/llm-fundamentals/exp_00044/summary.json)

## What was varied?

Keep [F00042](../00042-small-networks/README.md)'s 3,931-parameter
feed-forward network, optimizer settings, initial weights and within-text
presentation order fixed. Each predictor reads eight characters. Its final
four input characters select a model by a fixed random table. One hundred
fine routes merge to form one coarse route. Each observed model has its
own Adam moments and step count. Unused networks stay fixed.

Vary only the random partition of suffixes and the order of two phases
of four passes each. SG means Shakespeare then GPT-4 TinyStories. GS
means the reverse. Reuse the verified 2742 SG cell. In each of the other
three cells train both bank sizes. Test the first reversed cell before
starting a new partition and stop on a failed decision.

## Acquisition, retention and interference

Lower bits per character are better. First is the test of the first skill
at the switch. Retained repeats that test at the end. New is the final
test of the second skill. Damage is retained minus first. A win requires
at least 0.05 better retention without losing more than 0.05 at the switch
or on the new skill.

| Partition | Order | Models | First | Retained | Damage | New | Final mean |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2742 | SG | 200 | 2.7524 | 4.2050 | 1.4526 | 1.6355 | 2.9202 |
| 2742 | SG | 20,000 | 2.4967 | 3.1216 | 0.6249 | 1.4781 | 2.2998 |
| 2742 | GS | 200 | 1.6413 | 2.5139 | 0.8726 | 2.8373 | 2.6756 |
| 2742 | GS | 20,000 | 1.5284 | 2.0404 | 0.5121 | 2.4890 | 2.2647 |
| 31702 | SG | 200 | 2.7599 | 4.1808 | 1.4209 | 1.6460 | 2.9134 |
| 31702 | SG | 20,000 | 2.5181 | 3.1587 | 0.6406 | 1.4787 | 2.3187 |
| 31702 | GS | 200 | 1.6537 | 2.5063 | 0.8525 | 2.8619 | 2.6841 |
| 31702 | GS | 20,000 | 1.5285 | 2.0319 | 0.5034 | 2.5185 | 2.2752 |

The larger bank's lead on final Shakespeare after stories was 1.0834 and
1.0221. On final stories after Shakespeare it was 0.4735 and 0.4744. The
lead cannot all be attributed to better retention. The larger bank had
already learned the first source better at the switch in every case.

Counts ended at 2.5715 for S and 1.7122 for G in both orders, averaging
2.1419. They lost 0.0528 when S came first and 0.0545 when G came first.
[The count tree in F00049](../00049-cautious-branches/README.md) offers a
stronger baseline on the same probe material.

## Use and storage

For partitions 2742 and 31702 respectively, 12,821 and 12,963 networks saw
Shakespeare. Stories used 9,995 and 10,058. Both reached 9,201 and 9,258
of the same networks. The busiest 1% of the large bank received 26.18% and
26.06% of S examples and 35.72% and 35.71% of G. All 200 coarse networks
received both texts. The large bank made 5,929,659 and 5,930,922 local
updates, compared with 4,469,414 and 4,476,299. The order leaves these
totals unchanged.

The larger bank has 100 times the total neural storage. These comparisons
do not separate storage, optimization and isolation of different endings.
The second partition leaves both the weight seed and training streams
unchanged. We tested next-character prediction on two normalized texts.
Neither semantic reasoning nor generation quality was scored.

## Reproduction

Use `make test run verify page OUT=/tmp/routes44` with the archived F00042
source. All 18 tests passed. The complete retraining check reproduced
the state hashes, saved arrays, predictions, optimizer ages and summary
statistics. Check `summary.json` at the root for the order-aware comparison.
The nested result files reuse the original trainer's phase names. **In
those raw files S always denotes the first phase and G the second.** In
a GS directory the checkpoint called S4 was trained on stories first.
