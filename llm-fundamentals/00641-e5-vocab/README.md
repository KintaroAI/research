# F641 · Different token IDs can share a Qwen input embedding

[Diagnostic data and logs](/home/user/data/research/llm-fundamentals/exp_00641/001_vocab/) · [Plan](../tasks/00629-e5-vocab.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Blocked before question scoring.** Nearest input embeddings recovered
81/81 training tokens from [F638](../00638-e5-lexical/README.md), but
only **252/256** ordinary tokens sampled outside that list. The plan
required self-recovery of every token. No ownership result, training
or comparison with the 81-token reader follows from this study.

## What failed

Use the same Qwen2.5-3B-Instruct checkpoint and its 151,643 base
tokenizer IDs. Include individual byte fragments. Exclude the 22
added-only tokens and the 271 further unused embedding rows. The
[search](../dev/e5_memory/vocab.py) scores the unit-normalized BF16
input table in float32 blocks, with TF32 off and lower ID first in a
tie. The test queries that table with its own rows. The 256 queries
come from a uniform sample without replacement after removing the
81 training tokens, NumPy seed 641. We also checked a no-fixed-point
shift, synthetic ties and invalid input.

| Input ID | Nearest ID | IDs sharing the input row | Changed coordinates / 2,048 | Cosine in float64 |
|---:|---:|---:|---:|---:|
| 138110 | 126927 | 92 | 3 | 0.99999999858 |
| 140750 | 178 | 144 | 0 | 1 |
| 127158 | 124031 | 188 | 1 | 0.99999999996 |
| 141942 | 124031 | 600 | 2 | 0.99999999995 |

In every failure 1,941 other IDs were within 0.00001 of the winning
float32 score. For one the chosen vector was identical. For three a
different vector scored as well or better at this precision. Moving to
higher precision alone cannot recover which copy of an identical vector
was originally written.

## Independent check

The [diagnostic](../dev/e5_memory/vocab_ambiguity.py) read the input
weights directly from safetensors and matched every row against the
loaded reader. It grouped complete row bytes by digest, checked each
bucket byte for byte and independently sorted those bytes. Both gave
149,773 distinct vectors. Of these, 149,717 occurred once and **56
vectors represented 1,926 IDs**. The largest group had 600. Four of
the 256 sampled IDs belonged to a shared group. The 81 training IDs
had no ambiguous self-match. These numbers apply to this checkpoint
and representation. An alias in the input table says nothing about
the ability of an unrestricted output head to select a particular ID.

The [admission check](../dev/e5_memory/vocab_gate.py) stopped at
the token probe. The [planned transcription](../dev/e5_memory/vocab_write.py),
[reader](../dev/e5_memory/vocab_run.py) and [answer audit](../dev/e5_memory/vocab_audit.py)
did not run. The remaining preflight cells are unmeasured. The lab
record is blocked. All other evidence is a diagnosis of the failure.

**Next reader design.** For exact text preservation, store the original
ID or keep the source. For supplying an input embedding, test a different
criterion. Group byte-identical rows. Use a canonical ID only to supply
that vector and rescore close candidates at higher precision. Require
exact input vector recovery for every probe including all four failures,
and report ID recovery separately. Verify equivalent reader logits
before any question comparison. No ambiguous items should disappear
from the denominator.

Verified 1 January 2027 · Tag `exp/00641`. Plan `ec6ac773`,
original preflight `0d297a28`, diagnostic `1e8a7f54`. Use F627,
F634–F638 archives, the pinned Qwen weights and one RTX 3090.
The first command is expected to stop at self-recovery. Run the second
on the same empty output directory for the independent diagnosis.

```sh
output="$(mktemp -d)"
make -C llm-fundamentals/00641-e5-vocab setup check OUT="$output"
make -C llm-fundamentals/00641-e5-vocab diagnose OUT="$output"
```
