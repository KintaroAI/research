# F665 · Checking a known participant resolves most ambiguous shortlists

[Plan](../tasks/00653-e5-confirm.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00665/001_confirm/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Pass on these archives.** Confirm solved 409/512 combinations on
all 16 questions, against one for the top E5 result. The 408 extra
combinations cleared the required 52. Each required paired interval
was positive. Confirm also cleared the separate proximity target of
377. It shared 393 successes with the full Aligned index, gained
16 and lost 25. Adding the hand-coded color and role key within the
same four candidates kept all 409 and solved another 20 (Rule4).

The first E5 result identified 4,357 events. Checking the known role
corrected 3,744 and broke 19, reaching 8,082 of 8,192. This raised
grounded answers from 4,288 to 7,994. There were 65 cues with no
matching name, 4,440 with one, 3,649 with two and 38 with three.
Order matters. Selecting the **last** match solved only ten complete
combinations. Reversing the role solved none.

Of the 198 remaining errors, the source was missing from the four
three times. On 71 the known role failed to match, 36 had an earlier
match and 88 failed at the final reader. With perfect choices within
the four, this reader could solve 8,092 prompts and 440 combinations.
Supplying the true event directly gave 442 combinations. An archive
with no valid event would expose a weakness of unconditional fallback.

## One extra question for the reader

For “Who gave the red box to Sarah?”, the known person is the receiver.
Check the same four candidates that E5 returned in
[F662](../00662-e5-cues/README.md). For each candidate look at the
frozen reader's answer about the owner **after** the transfer. Select
the first that says Sarah. Fall back to the first E5 result on a miss.
When the giver is known, check the owner **before** instead. Finally,
use the selected event to answer the requested role.

Confirm sees four addresses in E5 order, the supplied person's name
and the four known-role answers. It has no access to the requested
answer during selection. E5 sees the whole cue including color.
The reader checks no color explicitly. The synthetic grammar still
determines which participant to ask about.

## Compare selectors at the same candidates

The reader is Aligned throughout. A grounded success needs the right
address and right answer. A panel requires eight such answers for
a pair and color in one wording. Joint requires both wordings, all 16.
The last column gives the paired 95% interval for Confirm minus each
selector, in percentage points of joint successes. The Aligned and
Text index references search the full archive. All other named
four-candidate checks keep E5 order unless specified.

| Selector | Right event /8,192 | Right name | Grounded | Panels /1,024 | Joint /512 | Interval |
|---|---:|---:|---:|---:|---:|---:|
| Confirm | 8,082 | 7,994 | 7,994 | 909 | 409 | — |
| E5 | 4,357 | 4,288 | 4,288 | 6 | 1 | +69.73 to +88.28 |
| Pos2 | 3,808 | 3,781 | 3,781 | 1 | 0 | +69.92 to +88.48 |
| Pos3 | 15 | 17 | 15 | 0 | 0 | +69.92 to +88.48 |
| Pos4 | 9 | 9 | 8 | 0 | 0 | +69.92 to +88.48 |
| WrongRole | 89 | 45 | 45 | 0 | 0 | +69.92 to +88.48 |
| Shift | 46 | 42 | 39 | 0 | 0 | +69.92 to +88.48 |
| StrictRole | 8,057 | 7,974 | 7,974 | 909 | 409 | +0.00 to +0.00 |
| LastMatch | 4,457 | 4,411 | 4,411 | 47 | 10 | +67.77 to +86.72 |
| PriorRole | 7,472 | 7,401 | 7,401 | 550 | 162 | +36.72 to +58.98 |
| TextRole | 8,142 | 8,045 | 8,045 | 921 | 420 | -5.47 to +0.00 |
| Rule4 | 8,109 | 8,026 | 8,026 | 929 | 429 | -8.40 to -0.78 |
| Rule4Local | 8,111 | 8,029 | 8,029 | 931 | 430 | -9.18 to +0.20 |
| Aligned | 8,099 | 8,017 | 8,017 | 919 | 418 | -7.03 to +2.73 |
| Text | 8,192 | 8,095 | 8,095 | 943 | 442 | -11.52 to -2.54 |

Pos2 through Pos4 always select that position. WrongRole checks
the opposite role. Shift moves a confirmed result two positions
cyclically. StrictRole abstains when no match exists. LastMatch uses
the last passing event. PriorRole and TextRole change only the reader
used to check a candidate. Rule4 matches the Aligned name, color and
role key within the same four candidates, in E5 order. Rule4Local uses
the earlier archive tie order. Aligned and Text use their full key
indexes with no fallback. Ties fail to match.

Resample the two casts independently 20,000 times with seed 665.
Hold the retrieved sets and reader responses fixed and retain both
colors together. These intervals describe sensitivity to the cast
of 32 familiar participants. They omit seed and archive uncertainty.

## Cost and checks

Checking candidates used 32768 logical reads, 8192 distinct event and role requests and 8132 distinct input prompts.

Answering used 8192 logical reads, 8102 distinct event and role requests and 8056 distinct input prompts.

Together these used 40960 logical reads, 8192 distinct event and role requests and 8132 distinct input prompts.

The replay uses 524,288 E5 comparisons. Every reader response comes
from a pinned [F656](../00656-e5-mixed/README.md) prompt. No inference
or training ran. These counts cannot predict fresh inference latency.

Admission reproduced the previous top fours and all baseline outcomes.
Selections were written before joining targets. Independent replay
checked the stored prompts, top-two winners, all control choices,
address identities and resampled scores. Each question was guaranteed
one matching event within the supplied archive of 64. Coverage at four
was unusually high. The ability to reject a missing event is a
separate question.

Use the pinned inputs and a new destination from this directory.

```sh
make setup check OUT=/tmp/confirm-new
make rank score audit OUT=/tmp/confirm-new
```
