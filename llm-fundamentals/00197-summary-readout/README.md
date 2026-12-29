# F197 · Where does a reader confuse letters across a space?

**Negative** · [Plan](../tasks/00185-summary-readout.md)
· [Driver](../dev/summary_readout.py) · [Recount](../dev/audit197.py)
· Code `205197ed` · `exp/00197`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00197/001_readout/verified.json)

## Question

[F194](../00194-latent-pair/README.md) could barely recover two
unedited phrases. Would a reader that looks at a single restored
state avoid mixing letters between the words? Freeze F157 Dense
1461, the F190 Ordered codec and the F191 reader. Fit two identical
132,096-parameter classifiers for 1,000 updates on the same natural
endings. One sees the source layer-two states, the other sees those
decoded from one vector per eight states. Test each on both sources.
The older F191 recipient also differs in training data and context.

## Results

Complete endings out of 1,024 on separate report rows 368–383.
The last two columns use the same restored states.

| Ending | Raw probe on source | New probe on source | Raw probe on restored | New probe on restored | F191 |
|---|---:|---:|---:|---:|---:|
| Natural | 1,023 | 1,019 | 949 | 970 | 995 |
| big cat. | 1,024 | 1,024 | 939 | 935 | 277 |
| red cat. | 1,024 | 1,024 | 1,011 | 997 | 985 |
| big dog. | 1,024 | 1,024 | 999 | 960 | 1,009 |
| red dog. | 1,024 | 1,024 | 1,018 | 993 | 1,003 |
| new cat. | 1,024 | 1,024 | 850 | 861 | 958 |
| new dog. | 1,024 | 1,024 | 432 | 344 | 192 |

For **big cat.**, even the classifier fit on source states read
91.70% of the restored phrases. The first failure depended heavily on
the reader. For **new dog.**, the replacement cut fifth-byte errors
(the d) from 544 to 20 but third-byte errors (the w) rose from 601
to 662. The new reader gained 14.84 points and reached only 33.59%,
missing both the 20-point improvement and 75% per-phrase thresholds.
The raw probe also failed here after reconstruction. This localizes
an obstacle to using reconstructed states. It cannot prove the message
lost the information. No edits or generalization claims follow.

## Checks and reproduction

The direct control passed every phrase on validation and report.
The prior six counts matched, rolling the raw response hurt accuracy
by 97.31 points on natural validation bytes, and both trained probes
moved from a matched start. Five unit tests and the shared suite
passed. Saved predictions were counted independently against the
original bytes. Single initialization, one alignment, artificial
suffixes and a 3090. The report rows are additional open diagnostics.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```

Use the saved F157, F190, F191 and F194 inputs. Run the second line of
Make targets only on passing the [setup criteria](../tasks/00185-summary-readout.json).
