# F653 · The shortlist changed no names and permits a smaller readout

[Plan](../tasks/00641-e5-folded.md) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00653/001_folded/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Both checks passed independently.** Searching all ordinary Qwen input
tokens for each name reproduced [F651](../00651-e5-identity/README.md)
exactly. Separately, keeping its 81 choices let us reduce the deployed
name readout from **17,457,800 to 664,848 bytes**. Both variants
reproduced the same errors too. The smaller matrix can only choose
from the fixed vocabulary. Neither test introduced new words.

## Which questions changed?

In each variant the two names matched F651 in **4,608/4,608 positions**.
All 6,144 requests had identical top two output IDs and corresponding
logits. This includes every tie and every originally wrong answer.
Forcing the first actor order or using unrelated memory solved zero
complete panels in every group. The controls reuse the corresponding
predictions with the address changed.

| People and verbs | E5 input | Answers /1,024 | Panels /128 | Distinct panels /96 | Ties |
|---|---|---:|---:|---:|---:|
| Old | Raw or eight-bit | 1,015 | 119 | 90 | 2 |
| New people, old verbs | Raw | 977 | 87 | 66 | 1 |
| Old people, new verbs | Raw | 1,010 | 118 | 89 | 0 |
| New | Raw or eight-bit | 1,016 | 120 | 93 | 0 |

Each input format counts separately. One panel needs eight untied correct
answers over two roles, orders and verbs. Changes were zero for every
pair, so all paired intervals are [0, 0] on these records (24 clusters,
20,000 draws, seed 653). Repeated questions and reused inputs mean these
are far from 6,144 independent tests. The [audit](../dev/e5_memory/folded_audit.py)
counted 3,144 distinct transcribed prompts across the comparisons.

## Open vocabulary

We reproduced the aligned F651 vectors from the stored E5 records.
[Open](../dev/e5_memory/folded_run.py) compares each of the two name
positions with 151,643 ordinary input tokens. Byte-identical BF16
embeddings share the lowest ordinary ID, leaving 149,773 distinct
choices. Two float64 passes scored 690,153,984 candidates each with
different normalization order. No winner or runner-up changed and
no margin triggered extra certification. The smallest winning cosine
gap was 0.00014690, in the new people with old verbs group.

The other six positions are unchanged. [F647](../00647-e5-certify/README.md)
already checked the three other variable positions. Qwen's answer
always uses its full output layer. This removes one possible
explanation of the 11 to 87 improvement. The shortlist did not steer
names toward the right answer on this set. We still supply an address
and a fixed grammar.

## Smaller readout

For each name let z contain 256 hidden activations, 768 scaled E5 features
and a bias. W produces its word vector. If V holds the 81 normalized word
vectors, the highest cosine is the highest entry of zWVᵀ, since dividing
by the positive norm of zW cannot change the order. We [multiply W by Vᵀ
once](../dev/e5_memory/folded.py), store float32 coefficients for a
1,025 × 162 matrix and perform the comparisons in float64.

* Preparing the matrix takes 340,070,400 multiply-accumulates. Subsequent
  readouts need 166,050 per event in place of 4,530,176. The count covers
  only these two positions and omits normalization and sorting.
* Stored weights and token IDs use 26.3 times less space. This excludes
  file headers, the frozen reader, E5, the other positions and features.
  Keep the original weights and training statistics for later updates.
* Across 373,248 scores the maximum absolute error against the direct
  float64 product was 2.001 × 10⁻⁷ or less. The largest computed rounding
  bound was below 1.164 × 10⁻⁶. All winners were separated even allowing
  for the bounds. The smallest unnormalized gap was 0.00014278.
  These margins apply to this data and precision.

## Verification

Before selection we reproduced both earlier flagged choices, direct
logits on 81 familiar and 256 other token probes, displaced addresses
and the six F651 comparisons. Synthetic checks included damage, ties and
zero vectors. The 12,288 new reader calls took about 50 seconds in
timed batches on one RTX 3090 with 6.61 GB peak allocated in this phase.
This excludes selection, admission and the audit. We did not measure
an end-to-end speedup. No fitting or closed exam. Code at `5e518c6a`.
Use the pinned predecessor outputs and the same frozen Qwen checkpoint.

```sh
cd llm-fundamentals/00653-e5-folded
out=$(mktemp -d)
make setup check OUT="$out"
make select test audit OUT="$out"
```
