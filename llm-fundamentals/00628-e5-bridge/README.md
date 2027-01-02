# F628 · A correct intermediate name was insufficient for a later city question

[Plan](../tasks/00616-e5-bridge.md) · [Open pilot](/home/user/data/research/llm-fundamentals/exp_00628/001_bridge/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Stopped before testing recalled vectors.** On original text Qwen
named the correct owner on every pilot transfer. It then picked
the correct city on 298 of 512 requests and solved zero of 16 full
panels. This failed the planned text and intervention checks. Only
the pilot ran. The main city test remains unused.

## What changed?

In [F627](../00627-e5-reader/README.md) we appended visits before
asking for the city in one answer. Raw text gave 382/512. Here the
[reader](../dev/e5_memory/bridge_path.py) answers the ownership
question first in the same chat. Append its single generated token,
a turn boundary, two statements about visits and a question about
“that person”. No correct name is supplied. For example

> John gave the black box to Ben. Who had the box before the transfer?
>
> John
>
> Ben visited Dallas. John visited Austin. Which city did that
> person visit? Reply with just the city name.

For this example the answer was Austin. Reversing the two visit
lines made the answer Dallas. Their meaning and the owner stayed
the same. We tested both assignments and both orders throughout.

| Original event | Owner / 512 | City / 512 | Both actor orders / 256 | All 32 / 16 | First listed city | Second listed city |
|---|---:|---:|---:|---:|---:|---:|
| Present | 512 | **298** | 53 | 0 | 390 | 118 |
| Missing | 0 | 256 | 0 | 0 | 404 | 108 |
| Present, exchanged generated name | 0 | 232 | 6 | 0 | 406 | 101 |

There were 128 requests for the first decision,
each reused in four later variants. The 16 source panels had nine
distinct name pairs, 60 distinct transfers and 120 distinct owner
questions. Counts are occurrences. A tie at either step fails. The
last two columns can omit ties and other outputs.

**The reader relied heavily on display order.** Swapping only
the generated name for Qwen's actual answer to the opposite actor
order changed 78/512 responses. Accuracy dropped by 66/512, or
12.89 percentage points, below the 25-point requirement. With
the intact name, reversing only the display order left the same
prediction on 93/256 pairs. Original accuracy was 122/256 before
and 176/256 after the transfer, 133/256 for gave and 165/256 for
received. The required 85% overall, 75% for each role and verb,
four complete panels and 70% reversal pairs all failed. Empty
memory met its control criterion.

The direct pilot and the two-turn pilot differ in question timing,
wording and computation. Their 84-answer difference is descriptive.
Only the wrong-name intervention holds all other inputs fixed. This
pilot cannot decide whether a recalled vector preserves city links.
We did not train anything or give the second prompt a ground-truth
owner. The next proposal is to repeat the generated name explicitly
in the question and qualify that change on original text first.

## Audit and reproduction

The [scorer](../dev/e5_memory/bridge_score.py) checks whole panels,
ties and one-error controls. [The pilot](../dev/e5_memory/bridge_run.py)
reproduced the earlier owner outputs, verified the complete original
token sequence and compared actual embedding logits with token-ID
logits exactly. [Independent recount](../dev/e5_memory/bridge_audit.py)
checked the 512 rows against the first token, order and visit mapping.
[Display sensitivity](../dev/e5_memory/bridge_stop.py) is post hoc.
The lab recorded both failed gates in `blocked.json`.

The original uses 32 positions for the owner and 65 for the complete
second input without KV reuse. Empty uses 24 and 57. The first passes
took .83 and .43 seconds across 128 inputs. The second passes took
7.51 s with text including the verification pass, 3.21 s under
empty and 3.73 s with the substituted token. Frozen Qwen2.5-3B-Instruct
BF16, one 3090. Pilot at `00a1e1e5`, audit `f448ac9f`.
Verified stop 1 January 2027, tag `exp/00628`. Open data only.

With the F627 outputs and pinned Qwen model, from the root

```sh
export OUT="$(mktemp -d)"
make -C llm-fundamentals/00628-e5-bridge setup
make -C llm-fundamentals/00628-e5-bridge check
# The original control stops here with a nonzero exit. Audit the saved pilot.
make -C llm-fundamentals/00628-e5-bridge stopped
```
