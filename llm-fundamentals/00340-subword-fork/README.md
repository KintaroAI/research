# F340 · One tree with separate prediction and search heads

**Complete · Primary comparison inconclusive**
· [Plan](../tasks/00328-subword-fork.md) · [Training](../dev/subword_fork.py)
· [Heads](../dev/fork_heads.py) · [Scoring](../dev/fork_probe.py)
· [Tests](../dev/test_subword_fork.py) · [CPU audit](../dev/audit340.py)

**Splitting the heads raised the best forecast score to 56.15%.**
The clearest recovery in word search came when we also prevented
the forecast from changing the tree. This diagnostic met the
relative recovery rule. The primary split alone was inconclusive.
Neither cleared both absolute 25% search thresholds.

## Share the recording

[F332](../00332-subword-align/README.md) used one projection of each
16-subword message to search for a related passage and predict a
neighboring teacher vector. Both terms affected the projection and
the shared tree. Here one new projection starts from an identical
copy of the old weights. It adds 165,504 parameters, bringing the total
to 14,196,736 including the EMA teacher. There is no extra saved
message. The same 8,192 batches, optimizer, initial tree and loss weights
give two conditions.

* **Fork** lets both heads adjust the tree.
* **Detach** stops the prediction gradient at the input to its head.
  The head still learns from the tree, and the contrastive and copy
  losses update the tree. Because all gradients are clipped together,
  the forecast can still affect the step size.

## Results

| Arm | F313 | F328 | Top-ten precision | Hidden neighbor | Fresh 64 exact |
|---|---:|---:|---:|---:|---:|
| Copy | 12.50% | 13.41% | 8.76% | 12.46% | 95.70% |
| Sibling | 12.63% | 11.33% | 10.99% | 39.49% | 94.14% |
| Unpaired | 12.24% | 12.24% | 9.36% | 12.60% | 95.51% |
| Paired | 22.53% | 25.39% | 22.80% | 12.26% | 92.29% |
| Mixed | 18.36% | 21.61% | 17.67% | 52.23% | 90.92% |
| Fork | 20.96% | 23.83% | 20.46% | 56.15% | 90.77% |
| Detach | 23.18% | 25.13% | 22.92% | 52.94% | 92.14% |

F313 and F328 require one of eight passages with a different word
from the same group. Every correct retrieval in this comparison also
reopened all 16 IDs. Removing the noun from both panels leaves Fork
at 16.41% and 17.71%, Detach at 15.89% and 16.93%. Top-ten precision
uses the pooled F328 alternatives. All old 64-ID exact rates were zero.

* Fork improved search over Mixed by 2.60 points [−0.26, 5.47] and
  2.21 [−1.30, 5.60]. Both intervals include zero. Hidden neighbor
  identification rose 3.92 points [3.15, 4.71].
* Detach improved those search rates by 4.82 points [1.43, 8.33]
  and 3.52 [0.13, 7.03]. Its hidden score stayed close to Mixed,
  +0.71 points [−0.21, 1.68]. Exact recovery was 0.15 points below
  Paired. Its advantage is diagnostic and needs independent confirmation.

Each score comes from one training stream. Intervals resample whole
galleries or passages. [F344](../00344-subword-direction/README.md)
also shows why these eight-way forecasts cannot establish time order.
All alternatives except the true neighbor come from other records.
Testing two actual neighbors is a useful follow-up.

## Verification

Use source `db2034a9` and F257, F313, F314, F327, F328 and F332
on a 3090. Use a fresh `OUT`, then run `make test preflight` and
`make run verify`. The original weights and outputs matched, and
isolated gradient checks passed before scoring. Exact replay from
the saved weights and independent CPU recount passed. Data are under
`~/data/research/llm-fundamentals/exp_00340/`.
