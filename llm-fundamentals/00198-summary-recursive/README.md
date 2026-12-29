# F198 · Can one learned root retain eight ordered messages?

**Passed the relative order test** · [Plan](../tasks/00186-summary-recursive.md)
· [Code](../dev/summary_recursive.py) · [Recount](../dev/audit198.py)
· Code `b4a9d803` · `exp/00198`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00198/001_recursive/verified.json)

## Method

Use a frozen F157 Dense model, the F190 Ordered codec and the
independent F191 recipient. Turn 64 contextual states into eight
consecutive 256-value messages. Keep these (Children) or train a
second codec for 4,000 updates on natural text to represent them
by a single 256-value message. Compare averaging with a learned
decoder (Mean), learned pooling without explicit order (Set)
and learned pooling with positions (Ordered). All use serialized
FP32 messages. Reconstruct the states and feed the original upper
two layers. Only forecast the byte **after** each finished group.
The completed group can contain information about any byte in it.

## Outcomes

All 4,096 report groups. Exact eight is the fraction of intact child
groups. Agreement measures matching the native model's next choice.
Lower boundary bits per byte is better.

| Route | Correct bytes | Exact eight | Exact 64 | Boundary bits | Agreement |
|---|---:|---:|---:|---:|---:|
| Native | — | — | — | 0.7762 | 100% |
| Children | 99.50% | 96.44% | 76.44% | 1.0846 | 85.96% |
| Mean | 10.19% | 0% | 0% | 7.4887 | 8.72% |
| Set | 24.46% | 0.27% | 0% | 6.0208 | 15.19% |
| Ordered | 67.37% | 6.91% | 0% | 5.3629 | 26.68% |

Ordered relative state MSE was 0.3506 versus 0.7917 for Set and
0.9782 for Mean. Reversing the children raised it to 1.1046.
Exchanging roots across passages left 7.50% correct bytes.
Both helped verify that the recipient used the particular message.
Ordered passed every comparative gate. None of its 4,096 groups
was intact, and its next-byte loss was 4.5868 bits above Native.
Keep Children available when individual details matter.
[F200](../00200-summary-history/README.md) isolates older context.

A root costs 1,024 bytes versus 8,192 for Children or 65,536 for
the source states. The underlying text is just 64 bytes. The first
codec uses 6,866,944 bytes. Additional Mean, Set and Ordered weights
use 4,485,120, 6,858,752 and 6,866,944 bytes and took 19.1, 34.6 and
34.7 seconds to fit on a 3090. Each normalization costs another
1,028 bytes. Upper attention still sees expanded states. These
storage figures give no reduction in attention work.

## Checks and reproduction

One initialization, fixed 64-byte boundaries, 32 open report rows
384–415. Children cleared its per-position byte and prediction
controls. The setup checked matched starts, prefix causality,
split logits, actual updates and damaged messages. Six tests and
the shared suite passed. Verification reloaded the saved weights and
payloads. A NumPy audit compared predictions with the original file.
Use the F157, F190 and F191 archives, passing the setup before fitting.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
