# F595 · Can the reader reuse a conclusion before the question exists?

## Decision

F592 let a frozen reader act on two messages. F593 found that the
format determined which questions it could answer. Now derive and
store a new message *before* the later event or question arrives.
The narrow question is whether this actually preserves a relationship
for subsequent use. Check the nearest discrete counterpart, the
value of reasoning with the model, and the price of doing it twice.

## Stream and access boundary

Use the established F590 frozen Qwen reader, a single prompt at a
time, no gradients, no cache across decisions. Batching independent
examples is allowed. Keep the F594 Lexical selector on the two
original inverse English records. This is the explicit role prior.
Require its actual slots to pass a single-record check. Only open
synthetic cases. Hold out object and person pairs as before.

1. A contains two objects in colored boxes. B assigns the boxes to
   people. Write each separately with the frozen selector. Format
   the four slots with F594 punctuation. Never show raw A or B on
   the main path after writing.
2. At the end of B, visit each A object slot in order. Insert that
   vector into the fixed F590 owner query. Save the expected input
   embedding under Qwen's **entire next-token distribution** at
   temperature one, paired with the object vector. No candidate list,
   person dictionary, external question, later event, feedback, or
   other Qwen activations. Keep just the four resulting vectors T,
   two per object. Discard A, B and inference state from the read path.
   The sweep and its template are supplied. This is two first-token
   predictions, not an autonomously invented thought.
3. A new observation C says where both people are now, in ordinary
   English. A person keeps their objects. Only now ask which city
   contains a given object. Use the same four T vectors for both
   questions, both city assignments and both orders. Populate a
   short fixed frame with the two pairs. No generated prose or
   learned decoder. Charge every scaffold token. Score strict logit
   preference for the correct city over the other and report
   unrestricted first-token hits. Answer choices never enter Qwen.

## Cases and controls

Seed 595, 32 pilot and 128 evaluation scenes. Use two distinct cities
whose names occupy one token both initially and with a leading space.
For each scene cross B clause order, C clause order, both questions
and three independent assignment flips (64 rows). Keep the order of
names in C independent of the assignments. Within a fixed order
a complete group answers all 16 correctly. Also count scenes solving
all 64, and complete groups when A and B list colors in opposite
order. Measure how often each assignment flip gets both answers right.
Changing either owner mapping alone must reverse the correct city.
Changing both restores it. Include aligned and unaligned order
between the derived record and the new observation.

* Intact English A+B+C and the selected A+B vectors plus C with no
  intermediate conclusion. Full three-hop prompts are diagnostics.
* Oracle T+C and T made by the same writer using the highest-logit
  token instead of the soft mixture. Use Qwen's full vocabulary for
  both. Compare to a simple symbolic operation on the vectors,
  matching A and B by maximum cosine between color slots and copying
  the owner slot. Specify how word boundaries are handled. This
  control has a supplied rule. Include a same-position join as a foil.
* Hold each assignment fixed one at a time, feeding the *same saved
  vectors or observation* to the actual reader while the requested
  answer continues to change. No more than half the rows or zero
  complete groups permitted. Report ties as failures in every arm.
* Audit each premise in isolation including T, reusing the actual
  interface. Record the first-stage unrestricted top token, correct
  probability and paired accuracy separately from downstream answers.
  Include byte checks for the same writer outputs across late events,
  a fresh rerun and an independent CPU audit.

## Prerequisites and pilot choices

Check no train/test pair overlap, finite values, all expected token
boundaries, the forward assignment and double swap with independent
fixtures. Compare a perfect stored T with literal embeddings. Check
A, B and C alone at 85% each, using the actual embeddings for A
and B and the original C. Require at least 80% paired answers from
the actual A+B sweep and 90% when reading back an oracle T alone.
For the final T+C question compare two frames (owner has the object,
or owner then colon then object), with and without an explicit
instruction to find the owner then the city. Rank by complete groups,
rows, then simpler first. Use that same choice for all arms. Require
at least 80% of oracle T+C rows and 40% of complete groups. Stop on
failed interface controls, document causes and repeat qualification
if needed. A failed three-hop control limits comparisons with it.
No tuning on test groups.

## Evidence and cost

Require oracle T+C to sustain the pilot floors on the test.
For the continuous conclusion require 75% of all rows and 30%
of 16-answer groups overall and 20% of groups in opposite color
order, a positive lower 95% paired difference in groups against
each held assignment and against same-position joining. A point
miss rejects this operational target. An interval-only miss is
inconclusive. Report differences against the highest-token and
cosine joins without demanding superiority. Average all four
order variants within each scene before a paired bootstrap
(5,000 resamples of complete scenes with seed 5950).

Measure time, peak allocated bytes, write and read lengths and
persisted vector vs token storage. Charge the two writer calls
before amortizing over repeated questions. No search or long-context
speed claim. A tiny binary grammar and explicit lexical slots do not
establish general reasoning or emergent semantics. If these hold,
the follow-up should test a larger binding problem, a less scripted
join or actual retrieval. Leave time to replay, audit and archive.
Keep the closed exam sealed.

### Pilot amendment before admission

The original single-record A question asked for the color of the
*box*. The compact input only says e.g. “red: key. blue: pen.”
That probe scored 416/512, below the .85 minimum. Capitalization
was not the explanation. The case-insensitive top token also
scored 416. Keep that question in the analysis. Qualify the same
vectors directly by asking which color is paired with the object.
Keep the same .85 threshold and test the prompt on the same cases
as well as the held-out panel. Report the diagnostic prompt
dependence. This changes only the single-premise check, never
the sweep or location prompts. The primary comparison remains
unopened. Preserve the initial setup under pilot-title.
