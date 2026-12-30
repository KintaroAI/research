# F258 · A dense subword reader follows earlier names

**Passed on one start after a measurement repair** · [Plan](../tasks/00246-subword-dense.md)
· [Reader](../dev/subword_model.py) · [Training](../dev/subword_dense.py)
· [Name probes](../dev/subword_pairs.py) · [Independent audit](../dev/audit258.py)
· Source `5dbe347f` · `exp/00258`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00258/001_dense/verified.json)

**Changing the earlier name flipped the preferred continuation
correctly in 371 of 512 stories.** All three groups cleared their
registered floors. The reader still missed 36 of 67 transfer
stories with gaps of at least 1,024 bytes. A future summary has
room to lose information, but some failures already occur with
full attention.

## Name recall

Rebuild the [F228](../00228-fold-scatter/README.md) and
[F242](../00242-path-transfer/README.md) probes from the original
open documents. For two candidate names A and B, score both
continuations once after A and once after B. A win requires a
strict preference for A after A and B after B. The influence
per story is half the change in log₂ odds of A over B after
switching the cue from B to A. Costs average the negative log₂
probability of each complete matching or exchanged spelling.

| Stories | Paired wins | Required | Median influence, bits | Matching cost | Exchanged cost | Intervening IDs, min / median / max |
|---|---:|---:|---:|---:|---:|---:|
| F228 medium | 118/128 | 80 | 9.851 | 2.086 | 11.802 | 58 / 74 / 127 |
| F228 far | 93/128 | 80 | 7.259 | 3.452 | 10.623 | 151 / 187 / 433 |
| F242 transfer | 160/256 | 128 | 6.205 | 4.262 | 10.591 | 174 / 220.5 / 335 |
| F242 below 1,024 bytes | 129/189 | — | 6.470 | 3.810 | 10.635 | 174 / 213 / 265 |
| F242 at least 1,024 bytes | 31/67 | — | 4.238 | 5.538 | 10.464 | 235 / 270 / 335 |

The first three rows each required positive median influence.
The last two partition F242. There were zero strictly reversed
pairs. Equal-length cues and equal-length cues plus answers
both include every case. All actual names occupied one ID in
both positions. The probe cannot establish recall of names
spanning several subwords.

We verified document and template identities, aligned byte offsets
including any leading space and checked the segmented IDs against
the intact encoding for all four variants. We cropped only earlier
unrelated text, using one shared cut per story at a valid text
boundary, and right-padded with a text ID. Of 512 stories, 394
needed a cut. In 249 the retained unrelated prefix contained at
least one candidate name. The prefix remained fixed across edits.
Even the largest observed gap fits inside the 1,024-ID window.
The byte readers used different context, model sizes and training.
These results do not isolate the effect of changing tokenization.

## Language model and cost

Use the [F257](../00257-subword-corpus/README.md) open TinyStories
streams. The final model scored **2.00464 bits per subword**
against 8.37533 for training frequencies with add-one smoothing,
passing the lower-cost requirement. The first 256 complete report
rows covered 262,144 targets and 1,083,198 target bytes. Cost was
0.48514 bits per byte and top-choice accuracy was 64.57%.

The 6,764,544 parameters include a tied 14,098 × 256 table. Only
the first 10,000 rows supplied inputs and logits. Both query rows
and all 4,096 code rows stayed at initialization. Four pre-norm
causal layers use four 64-wide heads, RMS-normalized queries and
keys, rotary positions with base 10,000, a 1,024-wide GELU network
and a final LayerNorm after the stack.

Seed 2581 shuffled complete rows of 1,024 consecutive shifted
targets. Eight rows per update gave 48,421 updates and 396,664,832
targets in one pass. Four rows and a 372-target tail fell outside
complete batches. Use mean cross-entropy, fused AdamW with betas
0.9 and 0.95, decay 0.05 on matrices except the table and norm
clipping at one. The learning rate rose to 0.0005 over 1,000 steps
then followed a cosine to 0.00005. The RTX 4090 used FP32 weights,
BF16 autocast, Flash attention and captured updates. Training and
scheduled validation took 453.77 seconds, excluding graph setup,
final scoring and verification.

| Step | 0 | 500 | 2k | 5k | 10k | 20k | 48,421 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation bits/ID, 32 rows | 13.344 | 4.763 | 2.987 | 2.512 | 2.315 | 2.170 | 1.988 |

The 2k validation cost was below uniform (13.288 bits). All
logged losses and norms were finite. Only the terminal model was
eligible. The closed exam stayed sealed.

## Why the first attempt was blocked

The first run trained for 454.03 seconds. Reloading it and
repeating the same three-dimensional FP32 passage reduction gave
zero maximum difference. The alternate reduction differed by
**0.000268947 bits**, exceeding the 0.00001-bit limit, despite
identical top choices. At zero-based row 207, column 626 the
saved cost was 0.05889033 bits, the alternate FP32 cost 0.05915928
and a row-wise FP64 check 0.05915941. Spelling sums agreed within
4.0 × 10⁻¹³ bits. We excluded the entire run and retained its
[diagnostic log](/home/user/data/research/llm-fundamentals/exp_00258/measurement-stop/diagnose.log).

The [amended checks](../tasks/00246-subword-dense.json) flatten
batch and time for passage reporting. One FP64 path uses
cross-entropy and the other subtracts the chosen logit from
log-sum-exp. Before training we checked both against 8,192
analytic targets, half uniform over 10,000 IDs and half with
the desired logit 12.5 above the other 9,999. The largest error
was 1.78 × 10⁻¹⁵ bits. We also aligned the admission and CPU
audit metadata on `spec_sha256` after the earlier `task` alias
caused a schema mismatch.

We repeated the complete fit with the same seed, training objective,
optimizer and decision thresholds. The stored row order and rates
match exactly. The terminal weights differ. This GPU procedure
does not guarantee bitwise determinism. Use only the verified
second checkpoint, SHA-256
`9b493b9a5d4ff9907e4a6a0fc0be1887efe522e7ca8baf46b92fce653b384b9b`.
This remains a single-seed result.

## Verification and reuse

All 12 setup checks passed. Across the 512 scored and 16 separate
pilot stories, oracle, reversed and fixed preferences scored as
expected. Synthetic tests included unequal lengths and a shared
first answer piece. On the pilots, future edits left first-answer
logits unchanged, visible cues changed logits by up to 0.015625
and identical cues removed all differences. The two spellings
under both cues agreed within 1.30 × 10⁻¹³ bits. The tied projection
and 8,192 shifted targets matched exactly. Gradients reached all
parameter tensors, two batches at zero and positive learning
rates behaved as expected and the captured versus eager parameter
difference peaked at 0.0000602, inside 0.0001.

A fresh reload matched all passage choices. Alternate reductions
agreed within 5.33 × 10⁻¹⁵ bits per target and 9.05 × 10⁻¹³ bits
per spelling, both inside 10⁻⁵ bits. The CPU audit regenerated
the schedule, recounted training frequencies, target bytes,
subgroups and paired preferences, and reproduced the decision.
All seven local tests and the initial, repair and final shared
suites passed.

Use the [Makefile](Makefile) in this folder with `dev/venv`
(PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2).
Export `CACHE` as the absolute F146 cache path. The original
TinyStories JSON files and archived F228, F242 and F257 folders
are required. Override `F228`, `F242` and `F257` when using local
copies. The GPU commands have a 45-minute timeout each.

```sh
export CUDA_VISIBLE_DEVICES=1 OUT=$(mktemp -d)
make test preflight
```

Check admission before continuing. Verification calls the CPU
audit automatically. The explicit audit can also run separately.

```sh
make run verify
make audit
cmp "$OUT/scores.json" "$OUT/verified.json"
```
