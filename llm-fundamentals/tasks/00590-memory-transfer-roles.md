# F602 · Who gave the box to whom?

## Decision

F601 admitted a nearly perfect sentence mean. Make word presence
insufficient. Can an already trained language model turn a
directional event into a useful ordered record before a downstream
question, without fitting another reader? Use open data only.
Keep the previous tests separate.

## Balanced interventions

Use 128 independent panels per vocabulary. Two distinct people,
a box color, a single object, four ways to give or receive the
box. Cross person order with verb. The first person is the giver
with “gave the red box to” and the recipient with “received the
red box from”. Swapping the people changes both answers with
the same bag of words. Changing the verb reverses which position
answers the question. Use the original familiar and replacement
lists, distinct held-out person pairs as pools, and seeds 602,
1602. Disjoint 16-panel pilots first.

At write time the frozen Qwen reader sees one transfer at a time,
before the object or later question. Query both roles in separate
calls. Ask who had the box before and who has it afterwards.
Store both unrestricted first tokens. Compare with storing the
two expected input embeddings under the full next-token softmax
and reading each with the 32-name cosine dictionary from F600.
Do not send the answer choices to Qwen. Compare single-role reuse,
always choosing subject first and object second, an exact grammar
rule, and a plain mean of spaced word embeddings with the same
dictionary. Measure whether either F596 slot or the mean changes
under a pure word-order swap, including tiny rounding differences.
Also read the F596 second slot by nearest name. A decoder can
exploit numerical noise. Check exact order invariance by pooling
a canonical permutation as a separate control.

A later cue says which object the box contains. Ask both who
had it before and who has it now. A fixed before/after selector
returns one stored field. Its interpretation of the cue and
association of this event to the object are supplied. Include a
direct English Qwen call with original event, object and question.
This compares the same number of total Qwen calls across both
questions, with different prompt lengths. The stored case can
reuse the record without another model call. No history search,
updates, model-generated queries or separate working contexts.
Report the slot storage and cost.

## Criteria

Check both pilot vocabularies. Require 100% exact reference,
complete balance and token/embedding equivalence on every
pilot prompt. Verify no object in the stored event, name token
identity in the dictionary, zero perfect panels for the order
shortcut and canonical bag, and rejection of swapped roles,
ties and omitted tests. Qwen is the system under test. Its
inability to produce a role counts as an error. Do not tune its
prompts on results. Stop on failed interface or measurement checks.

Primary outcome is both roles correct across all four transfers
(8 decisions per panel). Require at least 80% individual answers
overall and at least half the familiar panels complete for the
unrestricted role record. Report both verbs and both roles
separately. Compare to ordinary Qwen reading the object question,
with 5,000 paired panel bootstrap draws at seed 6020. Require a
positive lower 95% bound to claim improvement. Otherwise report
uncertainty or loss. Report the upper bound imposed by a bag,
all negative results and all limitations. Verify exact replay,
then independently audit the panel decisions from archived traces.
Limit to one frozen comparison within the original time budget.
