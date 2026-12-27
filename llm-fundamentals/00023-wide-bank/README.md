# F00023 · 200 groups or 20,000 individual experts?

**Complete · 2026-12-27** · Source `exp/00023` · [Plan](../tasks/00010-wide-bank.md) · [Model](../dev/tiny_experts.py) · [Route check](../dev/expert_routes.py) · [Makefile](Makefile)

**The 20,000 individual units learned TinyStories best. They lost the most Shakespeare.**
The old loss rose from 2.4205 to 4.3643 bits per byte. With the same number of weights,
grouping the units into 200 experts of width 100 finished at 4.1337 on Shakespeare, but cost
0.0814 bits per byte on stories. Neither grouping won on both tasks.

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00023/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00023/summary.json) · [Expanded route check](/home/user/data/research/llm-fundamentals/exp_00023/full_routes.json)

## What ran?

We repeated the [small-bank test](../00022-tiny-experts/README.md) with 20,000 hidden units
in the middle feedforward layer. All three versions use 200 active units per byte, 5,630,976
parameters, the same initial weights, the same optimizer and the same ordered batches.
They select groups by current activation strength. The grouping controls which units must win
together. A full Transformer shares its attention, input and prediction head across all groups.
An individual expert is one hidden neuron with its own input and output weights. We did not
train 20,000 separate language models.

Each run has 1,536 Shakespeare updates followed by 2,048 TinyStories updates with no replay.
The held-out score reads 65,536 fixed target bytes on each corpus. Lower bits per byte (BPB)
means better next-byte prediction. All three cleared both acquisition gates.

| Experts × width | Active groups | Shakespeare before | Shakespeare after | Increase | TinyStories after | Training bytes/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200 × 100 | 2 | 2.6065 | 4.1337 | 1.5272 | 1.5514 | 148,532 | 1,192 |
| 2,000 × 10 | 20 | 2.4542 | 4.3616 | 1.9074 | 1.4904 | 145,577 | 1,207 |
| 20,000 × 1 | 200 | 2.4205 | 4.3643 | 1.9438 | 1.4699 | 127,869 | 1,362 |

Throughput excludes the validation and checkpoint pauses. This PyTorch implementation evaluates
both projections densely with masked responses. A 1% active fraction does not imply a 100-fold
speedup. The archived dense baseline from the smaller test finished at 4.3309 and 1.5581 BPB.

## Did growing the bank help?

For width 100, the larger bank improved final Shakespeare by 0.05009 BPB and reduced the increase
by 0.09838. It cost 0.01799 on stories. This technically passes the 0.05 and 0.02 thresholds,
by a margin small enough to need another seed. The other group sizes failed the retention test.
At width one, growth improved stories by 0.05365 but worsened final Shakespeare by 0.08110.
There is no general case for increasing capacity as protection here.

## Where did traffic go?

| Width | Groups used on stories | Effective share on stories | Share of traffic to busiest 1% | Traffic overlap between corpora |
|---:|---:|---:|---:|---:|
| 100 | 87.0% | 12.9% | 32.8% | 90.5% |
| 10 | 77.7% | 35.4% | 11.3% | 87.0% |
| 1 | 81.6% | 46.7% | 8.6% | 86.3% |

Effective share is the exponential of traffic entropy divided by the number of groups. Overlap
sums the smaller traffic share for each group between the final frozen probes. A unit counted as
unused on the final probe could have received training earlier. Broad use did not imply good
protection. The underlying attention weights and shared representations also moved.

On the first 8,192 Shakespeare targets, forcing original winner indices lowered final BPB by
0.0521, 0.1685 and 0.0321 respectively. Only the middle case qualified for a check over
the entire probe. Its score changed from 4.3616 to 4.2146, still far above the original 2.4542.
Only one third of its original winners were still selected per byte. The original choices
were stored solely for this test. Their partial benefit leaves open what changed outside the bank.

## Reproduction and limits

One exploratory seed (2701), one RTX 3090. Data paths, preprocessing, runtime and optimizer match
[F00022](../00022-tiny-experts/README.md#checks-and-limitations). In this directory run
`make test run verify page OUT=/tmp/experts23` in a fresh folder. Seven unit tests passed.
We reloaded the saved models, reproduced endpoint scores, counted the route overlap and repeated
the expanded intervention. The dataset and sample-order hashes match the earlier run. These
scores describe text prediction at short context. They do not establish story coherence or
retention at larger scale. Next, isolate the shared weights from the bank and check whether
separate routes to stable computations can help on a continuous stream.
