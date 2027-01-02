# F651 · A direct path from the stored vector recovered names after an update

[Explore the actual answers](/home/user/data/research/llm-fundamentals/exp_00651/001_identity/index.html) · [Plan](../tasks/00639-e5-identity.md) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00651/001_identity/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The learned repair passed.** On new names paired with old verbs, a
frozen Qwen reader solved **87 of 128** complete ownership panels, up
from 11 with the previous interface. The [perfect-name diagnostic](../00650-e5-actors/README.md)
reached 119. The new interface kept all 118 original successes and
solved 120 panels on the new group. Both mixed groups passed.

The main result uses **81 training tokens** as the available choices
for transcribing each name. The answer itself can be any Qwen token.
This shows that a useful identity signal remained in the E5 record.
It leaves open general language transfer, whether a smaller readout
would work, and whether the same choices win over the full vocabulary.

## What changed

[F637](../00637-e5-moments/README.md) put a 256-unit hidden layer
between an E5 vector and the predicted words. We let the two name
positions also read all 768 original coordinates directly. Each extra
coefficient starts at zero. The initial predictions stayed the same.
The remaining six positions are exactly [F647's](../00647-e5-certify/README.md)
discrete tokens throughout.

Before adapting, we summarized 2,688 old activations by their average
outer product, including the direct features and bias. During the update
we used only the stored statistic, the starting weights and 2,688 new
training examples. As in F637, the penalty is the average squared
change in the old training outputs. We used the original ridge
coefficient 0.00001131175 and scaled the added features by 9.3206
to match mean squared coordinate size. See the [equation](../tasks/00639-e5-identity.md)
and [solver](../dev/e5_memory/identity_fit.py).

## Who can the reader identify?

Each row uses 384 distinct events and 1,024 questions. One panel
requires all eight answers across two roles, verbs and actor orders.
There are 96 unique panels among the 128 scheduled. Ties count as
errors. No question enters the [choice of words](../dev/e5_memory/identity_select.py).

| People and actions | Both names, prior → new /384 | First | Second | Correct answers /1,024 | Complete panels, prior → new /128 | Unique panels /96 | Perfect names /128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old | 384 → 384 | 384 | 384 | 1,015 | 119 → 119 | 90 | 119 |
| New names, old verbs | 215 → 355 | 355 | 383 | 977 | 11 → 87 | 66 | 119 |
| Old names, new verbs | 364 → 376 | 377 | 383 | 1,010 | 99 → 118 | 89 | 127 |
| New | 346 → 384 | 384 | 384 | 1,016 | 84 → 120 | 93 | 120 |

The primary group gained 78 panels and lost two compared with F647.
All 87 successes also passed on the true text. Only 183/384 transcribed
sentences exactly matched the original wording. Two pairs of sentences
collided, down from 32. Of the 29 events still missing a name, all 29
missed the first name and one missed both. One had the names reversed.

## What ruled out easier explanations?

| Actor input | Old | New names, old verbs | Old names, new verbs | New |
|---|---:|---:|---:|---:|
| Aligned, closest word | 119 | 87 | 118 | 120 |
| Extra inputs shuffled during fitting | 119 | 9 | 102 | 72 |
| Extra inputs from the opposite order at read time | 115 | 0 | 50 | 0 |
| Two actor vectors sent directly | 121 | 24 | 89 | 121 |
| Two decoded names from a displaced event | 3 | 0 | 3 | 3 |

The shuffled fit has the same width, updates, feature marginals and
old penalty. It put both names in place on only 170 primary events.
Reversing only the extra inputs at read time got 12. Fixing the order
or supplying an unrelated event solved zero primary panels. Reversal
hurt Old much less than New. This suggests the later names rely more
on the added pathway. It does not identify a unique internal mechanism.

Paired panel gains on the primary group in percentage points, with
95% intervals over the same 24 original name pairs and 20,000 draws
(seed 651), were +59.38 over F647 (+40.88 to +75.91), +60.94 over
shuffling (+42.97 to +77.14), and +67.97 over reversed features
(+51.43 to +82.40). All passed. Choosing nearby words gained 63
panels and lost none versus sending the predicted vectors directly,
+49.22 points (+32.31 to +64.87). Continuous inputs actually had a
small numerical lead on the two unmixed groups.

Raw and eight-bit Old both kept 118/118 successes from the original
F627 continuous reader. Eight-bit Old also kept 114/116 from its own
earlier reference and solved 119 panels overall. Eight-bit New reached
120, up from 79 in F647. The two mixed groups used raw vectors only.

## Storage and limits

The augmented statistic contains 1,025 coordinates per axis. Packing
its upper triangle in float64 takes 4,206,600 bytes, up from 528,392 B
for the previous full statistic. Storing all old raw vectors would
take 8,257,536 B. An unpacked square here costs 8,405,000 B.
Retrofitting this version required the old training vectors once.
Their cross terms cannot be recovered from F637's old statistic alone.

The two name projections together take 16,793,600 B at float32,
12,582,912 B above the old readout. Each record needs 3,145,728
additional multiply-adds plus scaling. These are model-wide costs.
No new vector is stored per event. The reader still needs an address.
A fixed grammar, finite familiar names and repeated open questions
limit generalization. We have tested one update, not a lifetime of
them. The next check is whether unrestricted nearest-token selection
retains these gains.

## Verification and reproduction

All 17 checks passed. The original solve reproduced all 1,052,672
actor coefficients and the prior reader replayed all 6,144 prompts.
The joint statistic reproduced the old activation penalty to relative
error below 7 × 10⁻¹⁶ on the controls. Damaging alignment produced
40.4% error. An independent QR solution checked both fitted matrices.
Aligned and shuffled objectives were 0.0552 and 0.2771, both below
the embedded prior's 0.5166. The original CPU solves took about
3.94 seconds each. With a held vocabulary fixed in advance, two
cosine implementations agreed on every choice. The smallest gap
was 0.0000345.

The [reader](../dev/e5_memory/identity_run.py) used 125.8 seconds
for 30,720 requests on one RTX 3090, peaking at 6.61 GB. Setup,
controls, fitting and audits cost extra. The [audit](../dev/e5_memory/identity_audit.py)
independently checked the stored choices, unchanged positions,
repeated prompts including BF16 inputs, paired effects and all
decisions. The viewer passed 32 offline checks on two screen widths.
The closed exam stayed sealed. Use the pinned F627,
F634–F638, F647 and F650 outputs with the same Qwen revision.

```sh
cd llm-fundamentals/00651-e5-identity
out=$(mktemp -d)
make setup prepare check OUT="$out"
make fit select test audit page OUT="$out"
```
