# F378 · Synthetic transfer directions stayed tied to their training forms

**Negative on both tests.** Directed matched 2,042/2,048 assignments
with unfamiliar symbols in familiar frames. Its inverse score dropped
to **33.20%** on [F377](../00377-subword-handoff/README.md), where
the source is always predictable from “to” or “from”, and **19.53%**
for sales described with “charged” and “paid”. A control that lost
the direction labels during training did as well or better on both
inverse tests. All evaluated English sentences decoded exactly.

## What changed

We kept the Paired writer, the F375 architecture and the [F377
task](../tasks/00365-subword-handoff.md) fixed. We changed the data
and supervision. A generator supplied directions on 16,384 events.
It placed two distinct random subword IDs in the actor slots,
independently rendered two descriptions, and made a second version
of each with the participants exchanged.

| Example using X and Y for random symbols | Source | Recipient |
|---|---|---|
| X handed a cup to Y yesterday. | X | Y |
| Y took a cup from X yesterday. | X | Y |
| X passed Y a blue cup yesterday. | X | Y |
| Y got X's blue cup yesterday. | X | Y |

**Directed** learned which two messages kept the people in the same
roles. The reverse was always among the negatives. This is synthetic
role supervision. The generator defines the event. The symbols often
make no sense as English names. **Displaced** kept the same people
and object together but exchanged the assigned roles for a random
half of each batch. Both heads received identical packets and schedules.
No evaluation names, objects or verbs occurred in fitting.

## Identity, roles and a preposition shortcut

One-person choices reuse F377's name check. “Same” keeps the source
in the same mention slot. “Inverse” changes which person must come
first. Each cell counts correct choices, with both swapped queries
and identical alternatives across methods.

| Address | One /256 | F377 same /1,536 | Inverse /1,536 | Sale same /512 | Inverse /512 |
|---|---:|---:|---:|---:|---:|
| Directed | 239 | 1,237 | 510 | 468 | 100 |
| Displaced | 241 | 1,206 | 518 | 417 | 168 |
| Initial | 203 | 1,228 | 330 | 427 | 84 |
| F375 | 216 | 1,300 | 247 | 425 | 85 |
| Raw child message | 228 | 1,267 | 289 | 468 | 52 |
| Frozen content key | 253 | 1,424 | 131 | 419 | 116 |
| First mentioned person | 256 | 1,536 | 0 | 512 | 0 |
| Preposition rule | 256 | 1,536 | 1,536 | 512 | 0 |
| Scripted role | 256 | 1,536 | 1,536 | 512 | 512 |

The preposition rule takes the second actor with “from”, otherwise
the first. For **“Jack charged Bob for a ball today.”** Directed
selected “Jack paid Bob for the ball today.” The seller was Jack
and the buyer was Bob. “Bob paid Jack for the ball today.” keeps
those roles. All three sentences place the two names and “for”
in the same slots. Selecting the second actor with “paid” as well
as “from” solves this limited grammar. We assume a completed sale
to evaluate the participants, without inferring payment from the
charge alone.

The 33.20% F377 inverse score looks promising beside F375's 16.08%.
But Displaced reached 33.72%. Relative to Displaced, Directed fixed
258 such choices and broke 266. For sales it fixed 48 and broke
116. Directed did win both sides of more swapped inverse pairs
(37/768 and 9/256, versus 2/768 and 1/256 for Displaced). Those
counts remain small.

### Which verbs caused errors?

Every query verb stayed below chance on inverse decisions. Changing
name positions reduced the pull of the original ordering. With slots
fixed, Directed chose correctly on all same-form decisions but only
150/768 F377 and 40/256 sale inversions. With slots moved, same-form
choices fell to 469/768 and 212/256. Inverse choices rose to 360/768
and 60/256.

| Query | Same /256 | Inverse /256 | Query | Same /256 | Inverse /256 |
|---|---:|---:|---|---:|---:|
| gave | 194 | 74 | received | 210 | 75 |
| sold | 195 | 91 | bought | 218 | 77 |
| lent | 214 | 95 | borrowed | 206 | 98 |
| charged | 215 | 55 | paid | 253 | 45 |

The [registered gates](../tasks/00366-subword-seller.md) for the
pilot and one person passed. Both role panels missed the 70% inverse,
60% per order-by-placement cell, 55% inverse per verb pair and
ten-point inverse lead requirements. Multiple vocabulary groups changed
together. This leaves open which cues the fit used.

### What about the meaning of the verb?

Keep the people, object, placement and roles fixed. After “sold”,
for example, prefer “bought” to “borrowed”. Compare each counterpart
with both other candidates. Directed matched **1,725/3,072** (56.15%),
Displaced 1,587, Initial 1,687, F375 1,605, raw messages 1,739 and
frozen content keys 1,294. Directed selected the gift counterpart
over the loan counterpart 447/512 times. The reverse comparison
succeeded only 130/512 times. This is consistent with favoring
certain descriptions. Received is also compatible with a loan or
purchase. These conventional pairings provide weak evidence about
event meaning.

## Training and verification

One initialization of a 69,792-parameter 512 → 128 → 32 head.
The [fit](../dev/seller_head.py) reused the F375 symmetric contrastive
loss and cosine learning rates. Eight passes over 65,536 frozen
messages gave 1,024 CPU updates per head. Mean loss changed from
1.296 to 0.047 for Directed and 1.328 to 0.672 for Displaced from
first to last pass. On the pilot with 512 reserved symbols, Directed
scored 99.71%, Displaced 53.13%, Initial 54.05% and Raw 54.20%.

Readback preserved 131,051/131,072 synthetic actor IDs in fitting and
8,187/8,192 in the pilot. It reconstructed 65,443/65,536 and
4,089/4,096 complete messages, respectively. Every English evaluation
message survived, including the 512 new sale sentences. All 32 sale
blocks qualified. These are repeated, synthetic examples on one model.
No closed data.

Source `01a94ac4`. Five tests passed. The preflight reused the exact
F377 panels and independently reproduced its choices. Rerunning both
fits matched all arrays and scores exactly. A CPU audit independently
parsed the synthetic participants, checked held IDs, projections and
address outputs, and recounted assignment and lexical choices. Peak
GPU memory reserved was 799,014,912 bytes. Use the [Makefile](Makefile),
the 3090 and the F377 archive with dependencies. Logs and arrays live
under `~/data/research/llm-fundamentals/exp_00378/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before fitting.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
