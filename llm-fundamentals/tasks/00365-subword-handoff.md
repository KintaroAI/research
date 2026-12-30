# F377 · Does the learned match follow the giver or the first mention?

[F375](../00375-subword-actors/README.md) matched one repeated name
in each child perfectly, and still recovered 99.22% when the first
slot was a period. Now put **both people in each child** and vary
name positions independently of who gave what to whom. Freeze every
model. No fitting, tuning or closed data.

## Open example

| Use | Text |
|---|---|
| Query | Tim gave a ball to Sam today. |
| Same direction, correct | Today Tim gave the ball to Sam. |
| Same direction, wrong | Today Sam gave the ball to Tim. |
| Inverse, correct | Today Sam received the ball from Tim. |
| Inverse, wrong | Today Tim received the ball from Sam. |

Tim and Sam illustrate the rule. For measurement use all eight
Fresh pairs from F375. Use **gave / received**, **sold / bought** and
**lent / borrowed**, with **ball, book, toy, bike**. In the forward
form the source comes first with “to”, in the inverse form the
recipient comes first with “from”. Always describe a single transfer.
Both choices contain the same words, differing only in actor assignment.
Every phrase starts with a space and takes eight IDs.

Generate a query with “a” and both candidates with “the”. Choose
either form independently on each side. Independently put “Today”
first or “today” last, moving the two names from slots 1 and 6 to
slots 2 and 7 or conversely. Reverse the giver on each query and
repeat. This gives 96 complete blocks of 32 decisions. Within each
block, neither a fixed name, fixed choice, candidate alone nor token
counts can predict the answer. Keeping first-mentioned people together
wins all same-form decisions and loses every inverse one.

As a one-person check, use “Tim carried a ball to school today.” and
“Today Tim carried the ball to school.” with both possible IDs from
each name pair. Cross both positions independently, both people, four
objects and eight pairs (256 decisions). Here a single repeated name
does identify the correct option.

## Compare

* **Primary** use the frozen 32-value Matched address from F375. Take
  one child message per text. Choose larger cosine, crediting ties
  within 1e-9 halfway. Give no text, position, form or role information
  to the address. Repeat with Initial, Displaced, Raw child messages
  and the frozen F375 content key.
* Include three shortcuts and a known-good control. Count matching
  bags, matching first IDs and matching first-mentioned names. Recover
  the source by a scripted “to” versus “from” rule on decoded text.
  Keep these explicitly separate from model inference.
* **Diagnostic** compare the ordinary frozen [F258](../00258-subword-dense/README.md)
  language model using its own objective. Fix the prompt to the query
  followed by “ In other words,”. Choose the continuation with smaller
  summed negative log probability over all eight candidate IDs including
  the final period. Count ties within 1e-9 bits halfway. Compare the two
  reversed queries with identical candidate strings. Report strict
  paired wins when each query switch reverses the preference correctly,
  separately from individual accuracy. A fixed candidate preference
  gives 50% accuracy and zero paired wins. This prompt may be unfamiliar.
  Test first on the single-person control with the same prompt. Require
  at least 70% overall, 60% in every position pairing and 40% strict
  paired wins. If it fails report only that control and withhold its
  two-person comparison. Verify causal indexing and likelihood sums.

## Qualification and decision

Verify F375 weights and addresses and replay its observed choices.
Require unique, correctly rendered texts, no new name exposure during
address fitting, both swapped queries and both mention orders balanced.
Count exposure of all other IDs to the head. Do not assume novel
vocabulary for a frozen model. Verify a known role solution, direction
reversal, ties and the first-mention trap. Check decisions at thresholds.

Use exact 8-ID child readback for eligibility. Remove entire blocks
(relation, object, pair of people, every direction and placement)
if even one sentence fails. For the one-person control use blocks
by object and name pair. Determine eligibility **before scoring**.
Require at least 90% of all blocks in each test and 80% within each
verb pair. Keep the full data as a secondary readout. A failed gate,
nonfinite values or irreproducibility is inconclusive.

For each method report same versus inverse separately by whether
the name positions moved and by verb pair. For the Matched address
require at least 90% single-person choices, 70% each on same and
inverse, 60% in every same/inverse by moved/unmoved cell and at
least 55% inverse per verb pair. A miss is negative. This is a fixed
contrast between mention order and event roles. A “to/from” shortcut
can solve it. Passing cannot establish general grammar or reasoning.
The templates share words and are dependent.

Verify via a rerun and independent CPU recount. Use GPU0 (3090) with
a 10% cap for F375 replay and frozen inference, up to eight CPU threads
or workers, 12 GB host memory and 3,600 seconds per command. Allow
100 minutes for the study.
