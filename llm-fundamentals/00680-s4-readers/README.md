# F680 · Do the name failures survive a different reader?

**Verified** · 2 January 2027 · **Source** `exp/00680` (code `9772b045`) · [Plan](../tasks/00668-s4-readers.md) · [Campaign](../../S4_EXPANSION.md)

When S2 is hidden, why can the recovered text be correct while a previously perfect role reader chooses the wrong person?

Use F678 and three replicas of its supervised reader on the frozen F321 S2, all four frozen F679 parents and the existing open study rows. Keep the confirmation stories and actor pairs untouched. The concentration on Billy and Bob was discovered on these study rows.

## Reader dependence

Use only F678 familiar wording. Fit three replicas with the same 20,480 original training rows and architecture as F678, changing only initialization and sampling seeds to 6801–6803. AdamW at 0.001 with 0.01 decay, 3,000 updates, batch 256. No restored messages during fitting. Keep all final weights. Require 99% complete transfers on the original 6,144 study rows, at least 95% accuracy identifying each name in its correct role, and at most 1% correct on reversed roles before interpreting each reader. Require at least two qualified replicas. Verify F679 predictions and original reader before any new training.

Report exact triples, errors per true name and earliest versus later mention. Each name participates in 384 familiar transfers. Measure the drop for the worst name in each arm and the number of readers with a greater than five-point drop **on the same name**. Treat three or more qualified readers (including the original) failing on the same name as repeatable for this fixed parent and panel. Separately test intact inputs. Report whether a failure persists on perfect text. These are reader replications, not new parent seeds.

## Diagnose the disturbance

Feed the original first vector with the recovered second, then vice versa, as interventions only. Compare to a matched-size perturbation of the true message. Randomize only its displacement direction in the plane orthogonal to each original slot, preserving cosine, with four fixed draws shared across methods. Include decoding and writing S2 again as a slower deployable control. Keep all observations paired. Check that the name and direction counts agree with direct mention-position scoring. A mismatch with one or even several probes cannot demonstrate erased information when the words survive. Cap at 20 minutes.

## Result

**The same failures recurred across all four readers.** Training the reader again did not resolve them. With reconstruction and masking (RP), the frozen S2 decoder got every transfer word right. The four role readers made 141, 177, 130 and 183 mistakes. All 631 involved Billy as the first person mentioned. The readers failed together on 116 rows. Each got every original transfer right and failed every reversed control against its old label.

### Errors per 6,144 familiar transfers with S2 missing

The readers share architecture and training examples. Their initialization and minibatches differ. Each name occurs 384 times, 192 as first mention. The last column counts readers exceeding the preregistered five-point loss on the indicated name. We discovered these names in F679 and reused the same study rows.

| Parent | F678 | 6801 | 6802 | 6803 | Name | Errors on that name across readers | Readers above threshold |
|---|---:|---:|---:|---:|---|---:|---:|
| R | 134 | 129 | 179 | 182 | Bob | 610 | 4/4 |
| RC | 184 | 201 | 202 | 200 | Bob | 744 | 4/4 |
| RP | 141 | 177 | 130 | 183 | Billy | 631 | 4/4 |
| RCP | 154 | 175 | 140 | 185 | Billy | 654 | 4/4 |

With intact inputs all 24,576 decisions per arm across readers were correct except two RP errors for seed 6803. The per-name failure therefore depends on the omission. Bob and Billy are not the rarest names in the original F257 training stream. There were 144,280 and 118,017 occurrences of their respective single IDs, compared with 8,391 for Jim. This does not rule out exposure effects specific to a position or sentence.

### Which vector matters?

Counts below total four reads of the same 6,144 transfers, **24,576 decisions per column**. First only supplies the restored first vector with the original second, and second only does the converse. They are diagnostic interventions with privileged information. Random is the average over four random directions at the same per-slot angles and norms. Rewrite decodes the restored middle and re-encodes those eight predicted IDs, without privileged inputs. Exact-text errors require a perfect eight-ID restored middle.

| Parent | Both restored | First only | Second only | Random | Rewrite | Exact-text errors |
|---|---:|---:|---:|---:|---:|---:|
| R | 624 | 494 | 6 | 47.50 | 13 | 550 |
| RC | 787 | 683 | 1 | 56.75 | 122 | 158 |
| RP | 631 | 605 | 0 | 0.00 | 0 | 631 |
| RCP | 654 | 634 | 0 | 0.00 | 0 | 654 |

For RP using only the first recovered vector caused 605 errors compared with 631 using both. Keeping the original first vector removed every error. Equal-size random changes caused none. The error is directional and concentrated. The probe has a particular decision boundary in this learned space. Other readouts might behave differently. Comparing two error counts does not identify which individual errors they share.

RP and RCP could both be repaired completely by going through the frozen text decoder. This is strong evidence of an interface problem for this family of readers. It does not establish erased information. Four probes still share one supervised design. Neither new parents nor new study subjects were tried, and these are tightly controlled transfers. A test on naturally occurring nouns with no supervised role probe should help separate the two effects.

### Reproduce

[Experiment and interventions](../dev/expansion/readers.py) · [Probe](../dev/expansion/role.py) · [Independent CPU checks](../dev/expansion/check_readers.py) · [F679 models](../00679-s4-objectives/README.md)

Run `make check` and, after admission, `make fit audit` here with a fresh output directory. Run `venv/bin/python -Bm expansion.check_readers` in the dev directory for synthetic tests. The saved reader outputs and hashes were regenerated and the counts checked independently by true role and mention order. There were no parent updates. The noise comparison uses floating-point diagnostic inputs.

[Results](/home/user/data/research/llm-fundamentals/exp_00680/001_readers/verified.json) · [Every answer](/home/user/data/research/llm-fundamentals/exp_00680/001_readers/answers.npz) · [Hashes](/home/user/data/research/llm-fundamentals/exp_00680/001_readers/SHA256SUMS)
