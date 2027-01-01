# F604 · Which record should I open?

## Decision

F603 supplied the read program. Remove it. Given a natural-language
question and a starting item in an explicit activity, can a frozen
model request the right memories, then answer using only the returned
fields? Keep F603's records, case order, chronological cutoffs and
model. Reuse its two batches of 64 pairs with matched situations,
8 pilot pairs first. No parameter updates, closed data or new writer.
We are testing the reading policy on a known open benchmark.

## Policy

Supply the starting item, activity and allowed time. Open one contents
record and present a short numbered menu of possible next reads plus
a finish action. Available operations depend only on what is in hand.
Allow either unseen transfer round of this box or the latest visit of
a person named in a returned role. Each operation can be used once.
Make up to two more lookups. Order the options pseudorandomly without
using the answer or question type. At a choice take the single letter
with greatest logit among available actions. A tie stops as an invalid
choice. Report how often the menu restriction changes the model's top
token. The model decides when to finish, subject to the hard cap.

For the same final prompt, compare the model's route with the correct
addresses supplied by the evaluator and no memories. Ask the same
model to emit one unrestricted first token, a name, city or Unknown.
An exact top tie is a failure. No label, expected role, candidate names,
correct stamps or reference path in the policy. Print both successful
and failed traces. Keep the previous deterministic readout as a control
on the valid cases. A single working context contains only the question
and evidence already returned. Recreate that prompt from scratch
without hidden state. Count actual input positions, all logical calls,
misses and visits. Do not equate the costs of the different arms.

Use four plain question phrasings, one per F603 operation. Explicitly
ask to confirm both sides for a middle owner. Keep a paired version
of the final-owner question where round two is unavailable (hide this
one key, never supply anything after the cutoff), and an initial-owner
question at the later contradictory cutoff, using the same words.
Accept Unknown only for these two groups. Compare the oracle supplying
the right stored evidence to the same readout with no memory. Supplying
the correct city address bypasses a possibly damaged first owner.
No claims about arbitrary questions or choice of the first handle.

## Checks and thresholds

Admit only after all 256 original and 128 adverse pilot cases work with
literal reference requests and exact field interpretation, as well as
paired initial-owner reversals, independently known missing and
contradictory records and past cities. Check the real token interface
and order, distinguish an invalid letter, duplicate request and score tie,
and detect a right answer via an unrelated address. Require 100%
membership of all intended pilot reads in the emitted menus and exact
replay of activity and cutoff. The frozen language model is the subject.
Its mistakes on valid inputs count as results. If answering with supplied
evidence scores below 80% on a subgroup, limit that group's routing
claims to the observed request path. Keep the base pilot separate from
the main data and stop on precondition failure. Do not adapt prompts.

Primary outcome is the fraction of the 2,048 valid questions with the
correct answer and all required evidence. Order of the two middle
reads is irrelevant. An extra read of the same activity is charged,
with exact rather than sufficient path reported separately. Require at
least 80% strict success on each question and half the complete
16-answer pairs in each family, following F603. Require at least 95%
strict refusal separately on missing and conflicting evidence, and
at most 5% Unknown responses on valid questions. For refusal require
the actual missing key or conflicting witnesses. Count lucky answers,
premature stopping, read mistakes, answer errors and failure cascades.
Show the fraction recovered with supplied evidence and harm on the
same questions. Resample the 64 matched situation pairs 5,000 times
at seed 6040, keeping both vocabularies together. Report paired
differences with uncertainty. Repeat inference and audit from saved
actions and the journal. One study in 80 minutes on RTX 3090.

### Preflight correction before the comparison

The first setup used row number to seed the menu. Independent review
identified that paired clean and adverse prompts could then differ in
option order before the first changed fact. Keep that setup separately
as 001_choices and rerun admission in 002_choices. Use only the visible
activity, item and decision number to shuffle options. Require identical
first menus, first selected action and question text in both members of
each clean/adverse pair. No change to the answer prompt or thresholds.
