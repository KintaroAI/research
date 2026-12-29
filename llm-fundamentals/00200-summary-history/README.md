# F200 · Which old memories still change a name prediction?

**Negative for one root** · [Design](../tasks/00188-summary-history.md)
· [History intervention](../dev/summary_history.py)
· [Independent audit](../dev/audit200.py) · Code `2eb159b5`
· `exp/00200` · [Evidence](/home/user/data/research/llm-fundamentals/exp_00200/001_history/verified.json)

## Test

A recent state can already carry an earlier name. Separate that path
from reading older layers again. In each of 128 F195 stories with
a 256–511 byte gap, write name A or B into the first mention and
score both complete continuations. Use F157 Dense 1461. Split at a
64-byte boundary leaving 128–191 exact preceding states. Cross old
and recent layer-two states before the last two attention layers.
A strict success follows the old name under **both** recent contexts
for **both** names. The old effect in bits is half the change in
log odds, averaged over those recent contexts. The swapped inputs
are artificial but test which part actually changes the choice.

## Results

Counts out of 128. Positive counts include very small effects.
Bytes are the mean FP32 history payload with addresses where needed.
All alternatives expand back to full states for dense attention.

| Old history | Matched | Swapped | Strict | Positive | Median bits | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 95 | 94 | 94 | 128 | 7.972 | 224,256 |
| Repeated average | 1 | 1 | 0 | 36 | −0.056 | 3,504 |
| Eight children | 66 | 65 | 64 | 128 | 4.344 | 28,032 |
| Mean root | 0 | 0 | 0 | 64 | 0.004 | 3,504 |
| Set root | 1 | 2 | 1 | 65 | 0.004 | 3,504 |
| Ordered root | 0 | 1 | 0 | 105 | 0.176 | 3,504 |
| Ordered plus correct four positions | 94 | 92 | 92 | 128 | 7.292 | 7,602 |
| Ordered plus random four positions | 0 | 1 | 0 | 106 | 0.171 | 7,602 |

The Ordered root beat Mean and Set by 0.233 and 0.231 bits on
average, with paired 95% bootstrap intervals [0.172, 0.298] and
[0.173, 0.291]. Yet it missed both 80% requirements, 76 matched
wins and 6.38 median bits. Children also fell short, despite
[F198](../00198-summary-recursive/README.md)'s 99.50% natural byte
reconstruction. A weak preference rarely flips a complete answer.

Keeping four known states at the first mention restored 92 strict
wins against zero with a random disjoint span. Mean influence gain
was 6.62 bits [6.00, 7.25]. Both use privileged position information.
The open problem is locating useful detail without the answer key.
The 7,602 bytes omit the cost of finding or storing candidate spans.

## Verification and limits

Matched complete-name scores agreed with the F195 check at native capacity.
Input edits, matched-history controls, sign and scoring checks
passed. Five unit tests, the shared suite, a second construction
of the crossed inputs and a separate recount from saved logits
agreed. One frozen model on reused stories that fit in 2K. No
training or throughput claim. Use the upstream archives and run
the second stage only after the [admission tests](../tasks/00188-summary-history.json).

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
