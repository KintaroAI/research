# F378 · Can synthetic supervision teach a reusable direction of transfer?

[F377](../00377-subword-handoff/README.md) saw both names in every
message. The first-symbol address copied mention order, including
0/768 inverse choices when names stayed in the same slots. Test one
change to the data and supervision of the same size of address.
Every comparison reuses the exact same messages and alternatives
across methods. Freeze F332 Paired and keep closed material sealed.

## Teach direction

Make four 8-ID frames with different role spellings. In the examples
X supplies the object and Y receives it.

| Source first | Recipient first |
|---|---|
| X handed a cup to Y yesterday. | Y took a cup from X yesterday. |
| X passed Y a blue cup yesterday. | Y got X's blue cup yesterday. |

Use handed and passed for both source-first frames, took and got
for both recipient-first frames. Use a or the where an article
appears. Vary cup, hat, kite, doll, car, ring, bag and box and
the modifiers red, blue, old, new. Put yesterday or later first
(capitalized) or last. X and Y are distinct random IDs spelling
single alphabetic pieces with a leading space and at least two
letters. They are arbitrary symbols, often meaningless as names.
Exclude every training frame word and **all evaluation IDs** from
this symbol pool. Exclude all evaluation actors, nouns and verbs
from the entire fitting data. Shared function words include to
and from. Reserve 512 symbols outside training for a synthetic
test of transfer to unseen IDs.

Generate 128 batches each with 128 events using 256 different
actor IDs. For each event choose two independently rendered frames
of the same object and people. Render both orders of transfer on
each side, always swapping only the people. Shuffle the partner
rows. Give the learner only the frozen child messages and pairing
indices. True pairs have the same source, recipient and object.
The reverse transfer is always among the negatives. This is **synthetic
role supervision** supplied by the generator. There are no natural
English annotations.

Use all 65,536 messages in eight passes, 1,024 CPU steps per head.
Use F375's 512 → 128 → 32 network, input statistics from the new
fit, initialization, symmetric contrastive loss at 0.07 and cosine
AdamW schedule. **Directed** pairs roles correctly. **Displaced**
breaks direction while preserving both people and the object by
exchanging the assigned rows in a random half of the events per
batch, balanced independently of the frame. Use the same other
data and schedules. Also test Initial and the earlier F375 Matched,
raw child and content key. Check an independent eight-batch pilot
(4,096 messages) generated identically from the 512 reserved IDs.
Require 85% correct source assignment on the pilot for interpreting
role transfer. Failure here means an inconclusive fit. No tuning.

## Same candidates, different demands

* **Identity**. Replay the 256 one-person choices from F377.
* **Roles with the preposition cue**. Replay all 3,072 F377 two-person
  decisions exactly, preserving its counterparts and each placement
  of both names.
* **Roles without that cue**. Repeat F377's design for a sale with
  the same F377 people and objects but one new pair of descriptions.
  “Jack charged Bob for a book today.” asks who is the seller and who
  the buyer. “Bob paid Jack for the book today.” keeps these roles.
  “Jack paid Bob for the book today.” reverses them. Use both
  directions as queries and both forms as alternatives. Cross the two
  placements of today independently. Within each direction the name
  slots and the word “for” stay identical. There are 32 blocks of 32
  choices. Assume a single completed sale. The question concerns the
  same participants in those roles. A charge in isolation does not
  entail completed payment.
* **Meaning diagnostic**. On F377's inverse trials, keep people,
  direction, object and positions fixed. Compare the counterpart verb
  with each of the other two verbs in that direction (e.g. bought
  versus borrowed after sold). Use both binary comparisons. This
  tests lexical pairing. Received can also describe a loan or purchase,
  so this measures conventional counterparts, with no claim of entailment.
  It cannot rescue a role failure.

Choose the greater cosine on each packet comparison with half credit
for ties within 1e-9. Measure strict paired wins over both swapped
queries. Compare a first-name rule, a decoded preposition rule
(“from” means second, otherwise first) and a scripted role oracle
(also select the second on “paid”). The preposition cue suffices on
F377. On the new sale panel its inverse rate is zero. A learned
charged/paid lexicon could still solve that panel.

Report same and inverse by placement, individual verbs, paired
reversals and examples of changed errors. For each role panel require
Directed at least 70% same and inverse, at least 60% in each direction
by fixed/moved cell, 55% inverse on every verb pair, and at least a
ten-point inverse improvement over Displaced. Require 80% single
person. A miss is negative after the pilot qualifies. A gain confined
to F377 supports a familiar cue, with broader transfer unresolved.

## Before scoring

Verify F377 archived decisions and reuse its exact texts, packets
and comparisons. Check the actor swaps, label displacement, vocabulary
exclusions, hidden symbols, eligibility, diagnostic verbs, scoring
thresholds, and synthetic, mention and preposition controls. Require
all F377 reads intact. On the charge/pay panel only evaluate complete
blocks with exact child readback. Require at least 90% of blocks and
report the full panel too. Require 98% exact synthetic actor IDs
and 95% exact synthetic children in each of fit and pilot. Stop
inconclusive on failed qualification, nonfinite results or replay
disagreement. Independently recount from saved arrays on CPU.
Use the 3090 at 10% memory cap for brief inference, eight CPU threads
or workers and 12 GB host memory. Limit commands to 3,600 seconds
and the study to 100 minutes.
