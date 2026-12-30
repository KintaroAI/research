# F261 · Does next-word training change what a summary keeps?

**Complete · Negative on role retrieval** · [Plan](../tasks/00249-subword-prior.md)
· [Driver](../dev/subword_prior.py) · [Tests](../dev/test_subword_prior.py)
· [Independent recount](../dev/audit261.py) · Source `1526ba2a` · `exp/00261`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00261/001_prior/verified.json)

**Pretraining helped the original hard dictionary stay active. It did
nothing for the name-order shortcut in the continuous representations.**

## What changed

Load the text rows, four Transformer layers and normalization from
the verified [F258](../00258-subword-dense/README.md) reader. Leave
the two learned requests, eight read positions and 4,096 codes at
the [F259](../00259-subword-slots/README.md) random initialization.
Start a fresh optimizer. Keep the F259 order, rate schedule, clipping,
validation, early stops, GPU and isolated decode. Train the full model
on reconstruction, with the original VQ losses for Hard. Compare
the resulting geometry using the frozen [F260](../00260-subword-events/README.md)
protocol. All comparisons reuse open data. The closed exam stayed sealed.

| Model | Scratch exact spans | Prior exact spans | Prior correct tokens | Bits per ID | Replace both | Replace first | Replace second | Reverse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean | 98.10% | 96.56% | 99.51% | 0.064 | 1.50% | 50.45% | 50.49% | 10.81% |
| Vector | 97.96% | 97.52% | 99.65% | 0.052 | 1.50% | 54.18% | 40.17% | 99.64% |
| Hard | 0% | 3.42% | 35.91% | 4.882 | 2.20% | 13.77% | 13.38% | 1.63% |

An exact span requires all eight subwords to match in one of the
16,384 report spans. The last four columns give token accuracy
after changing only the messages. All three prior arms reached 10k
steps. Scratch Hard stopped at 5k. At that matched step on validation,
prior Hard used 1,810 pairs and recovered 34.22% of tokens. Scratch
used one pair and recovered 7.21%.

Prior Hard eventually used 152 symbols out of 4,096 in 8,909 distinct
report pairs. This is still a restricted vocabulary. The strongest
scratch remedy [F262 Spread](../00262-subword-bits/README.md) reached
52.81% token accuracy by changing code learning at the same payload.

## Does the closer message recover the same event?

| Prior model | Exact events | Preserved mention order | Reversed mention order | Change in reversed order |
|---|---:|---:|---:|---:|
| Mean | 100% | 100% | 0% | 0 points |
| Vector | 100% | 100% | 0% | 0 points |
| Hard | 0% | 63.40% | 39.04% | −10.96 points |

The test uses 4,216 novel clauses and 4,216 comparisons **per order**.
Ties receive half credit. Each event needs the correct sender, object
and recipient in a valid frame. On Vector's fixed group 350, comparison
10, “Then Ben handed the pen to Sue.” scored 0.6735 with the correct
paraphrase “Then Sue got the pen from Ben.” and 0.7712 with “Then Ben
got the pen from Sue.” All decoded exactly. This duplicates the earlier
mistake after substantial next-word training.

Vector met the one-point allowance for whole-span loss (−0.44 points).
It failed the role conditions. Its 95% paired interval for the change
in reversed-order accuracy was [0, 0] points against a five-point
minimum. Nearer messages improved decoded recovery by 100 points in
the same order and hurt by 100 in the other. Both continuous models
missed the 60% minimum in the second stratum and the required positive
decoded advantage. Prior Hard's reversed-order change had a 95%
interval of [−13.07, −8.88] points against the original all-ties
result. Its choices never recovered a complete event. Uncertainty
uses 5,000 paired draws of the 66 name pairs. The four forms are fixed
and names recur across pairs.

## Interpretation and safeguards

Pretraining also changed scale. The RMS of a text component rose from
0.0200 to 0.1620. Requests, codes and positions still started near
0.0200. Pretraining supplied another 396 million targets and 454
seconds of training on a 4090 before 105, 106 and 109 seconds for
Mean, Vector and Hard on the 3090. One seed cannot separate scale,
additional training and language knowledge. Reconstruction fine-tuning
may also change a previously useful language representation. A better
test of the role shortcut would keep the details frozen and predict
what follows the transfer.

Checks reproduced the original weight and batch digests, zero
optimizer state, both event oracles, isolated message reads and
gradients. A new process reconstructed the same payloads, scores
and top choices with loss differences up to 7.63 × 10⁻⁶ bits.
The CPU audit independently counted interventions, role effects,
name-pair intervals and the final decision. Four CPU tests and both
shared suites passed.

## Reproduce

From this folder use the [Makefile](Makefile), the F146 open cache
and the verified F257 through F260 campaigns. Override those absolute
input paths if needed. Use the shared Python environment with
PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CACHE=/tmp/tinystories-f146 CUDA_VISIBLE_DEVICES=0
export OUT=$(mktemp -d)
make test preflight
```

Check the setup against the registered thresholds before running.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification invokes the CPU audit. It can be run separately with
`make audit` and the same environment.
