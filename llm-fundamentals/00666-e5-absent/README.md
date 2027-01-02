# F666 · A plausible participant can hide a missing event

[Explore all matched examples](/home/user/data/research/llm-fundamentals/exp_00666/001_absent/index.html) · [Plan](../tasks/00654-e5-absent.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00666/001_absent/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**StrictRole failed.** With the right event present, the reader gave a
correct answer from the right record 97.34% of the time. With the event
removed, it rejected only 45.45% of requests. Both needed to reach 90%.
A tempting substitute had the same person in the right role with a box
of a different color in 4,387 of the 4,469 false accepts.

The existing Rule4 control reached 97.97% grounded and 99.58% rejected.
It checks the name, role and color through a hand-written interpretation
of the predicted words. It also changes how the role is recovered. This
comparison alone cannot isolate color.

## Two versions of the same question

Repeat [F665](../00665-e5-confirm/README.md) on its 8,192 requests.
Keep exactly 63 events in each archive. On one side drop a remote
distractor sharing neither person with the target. On the other,
drop the matching transfer. Select among the four best remaining E5
events or abstain. The choice receives no flag indicating removal.
Every method that chooses a record uses the same frozen Aligned reader
to answer. A tie cannot match.

For “Who gave the red box to Sarah?”, StrictRole takes the first
candidate where the reader identifies Sarah as the receiver. Confirm
falls back to the E5 leader. WrongRole checks the giver instead.
Text uses a key from the original sentence as an oracle within four.

## Matched outcomes

All counts except sets have denominator 8,192. The first three columns
are positive trials. Grounded requires the correct event and answer.
Rejection requires abstention on the corresponding deletion. Paired
requires both for the same request. Sets require all 16 pairs of
outcomes across roles, directions, orders and wording for a given
combination of people and color. There are 512 sets.

| Policy | Right event | Right name | Grounded | Rejected | Paired | Sets |
|---|---:|---:|---:|---:|---:|---:|
| StrictRole | 8,057 | 7,974 | 7,974 | 3,723 | 3,627 | 2 |
| Rule4 | 8,109 | 8,026 | 8,026 | 8,158 | 8,009 | 417 |
| Confirm | 8,082 | 7,994 | 7,994 | 0 | 0 | 0 |
| E5 first | 4,357 | 4,288 | 4,288 | 0 | 0 | 0 |
| WrongRole | 44 | 0 | 0 | 63 | 0 | 0 |
| Always abstain | 0 | 0 | 0 | 8,192 | 0 | 0 |
| Text | 8,189 | 8,092 | 8,092 | 8,192 | 8,092 | 440 |

## Why an incorrect record was accepted

Compare each selected original sentence with the known facts of the
cue. Unknown means the known participant was absent from that sentence.

| Policy | Wrong color only | Wrong role only | Both wrong | Unknown |
|---|---:|---:|---:|---:|
| StrictRole | 4,387 | 59 | 23 | 0 |
| Rule4 | 0 | 34 | 0 | 0 |
| Confirm | 4,387 | 3,780 | 23 | 2 |
| E5 first | 5 | 8,184 | 0 | 3 |
| WrongRole | 1 | 8,094 | 34 | 0 |
| Always abstain | 0 | 0 | 0 | 0 |
| Text | 0 | 0 | 0 | 0 |

## Checks and limits

Qualification reproduced all positive shortlists and all 8,192 prior
choices per policy for Confirm, StrictRole and Rule4. An independent
audit regenerated the two archives, candidate rankings, cue fields and
all decisions on 16,384 inputs per policy. It checked the outcomes
from the frozen choices. The example is a controlled deletion in a
small synthetic grammar with known roles, colors and archive boundaries.
No new model ran. Rejection rates here cannot establish calibrated
uncertainty on natural language.

From this directory with the archived inputs and an empty destination
run the following commands.

```sh
make setup check OUT=/tmp/absent-new
make rank score audit OUT=/tmp/absent-new
make page OUT=/tmp/absent-new
```
