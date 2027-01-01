# F603 · Can the first owner still be found after two handovers?

## Purpose

Build the first single-context implementation. Keep one chronological
journal and index, even across interruptions. Test whether F602's
explicit before and after answers survive interleaved histories, an
unseen verb family and subsequent evidence. Only open probes and
frozen Qwen2.5-3B-Instruct at the F590 revision on GPU 0. No updates.
One comparison and a disjoint pilot within the 95 minute ledger.
The overnight development window ends at 08:00 Chicago on 1 January
2027. Allow at most eight numbered comparisons in that window,
adapting each subsequent plan to observed failures. No training
from scratch or closed evaluations.

## Protocol

Two boxes with different colors pass between the same group of people
during a named activity. Each has two transfers, one per round. Vary
the order of the concurrent boxes independently in each round and
interleave visits by the actors. Later reveal which object each box
has contained all along. Ask for the original owner, intermediate owner,
current owner and the original owner's latest city. In a paired history
exchange the two original owners. Keep the remaining observations, order,
questions, cities and vocabulary identical apart from the activity key.
A suffix alone cannot distinguish the two histories. The city's source
must be selected using the actual first prediction. At least one other
actor has a different current city. Both possible original owners change
their city during the activity. Use only the latest observation as of
the requested time. Exact string keys, visible activity, explicit round,
type of observation, name of box, object association, city updates,
question type and program for composing answers are supplied. No event
address, owner, validity flag, future observation or label in a query.
Use recent versions in the same archive, never clear between histories.

Compare gave/received with handed/took, held out from F602. Use
new single-token people outside F602 in both. Match scenarios between
verb families and balance both grammatical directions separately at
each round. Pilot 8 pairs per family with separate people, seed 10603.
Main 64 pairs per family, seed 603. No tuning of prompts. Distinguish
complete paired successes (all 16 answers) from individual answers.
For valid questions resolve the requested role from that round.
Check the handoff by comparing the end of round one with the start
of round two on the middle question. For missing reports request the
missing evidence. Different reports about one transfer of equal authority
make that link ambiguous. Identical reports are harmless. Do not call a
later city update a contradiction. Ask early for a missing second event,
repeat a real first report, add a contradictory first report after the
clean questions, then reissue those questions at the earlier cutoff after
later activities. Score those auxiliary probes separately. No need to
re-read all prior text to operate on the journal.

## Comparisons and costs

Use exactly F602's two unrestricted first-token role prompts per
observation. A tie or unusable role is a failure on valid cases. Store
each record once. Compare with a grammar rule (knows all patterns),
a subject-first writer, no memory, a stale city read, and direct English
Qwen given the entire relevant activity in order with both boxes and
all updates. English gets its correct activity for free. Four original
transfer observations and eight valid questions cost eight Qwen calls
per history in each neural arm. Count positions separately. Do not
bill auxiliary probes to either main arm. Report them separately.
Freeze the writer and isolate inference prompts when batching.
Charge all logical lookups even on misses, and report worst node
visits and actual journal bytes. Only the indexed path with bounded
key, fact and query size has O(log N) operations. Account for building
and restarting the index separately.

## Admission and decision

A correct literal record through the actual index, a separately supplied
address and the scoring reference must agree on every pilot decision.
Check stamps, updated and earlier reads, single-token identities, payload
round trips and Qwen input equivalence. Demonstrate that the stale read
fails the city, the position rule fails on inverse verbs, and known
corruptions of evidence and scores are rejected. Verify continuous
and restarted reads agree. Check all four verbs and both roles. Stop
if a setup requirement fails. The writer's predicted roles are the
subject of this comparison. Count every wrong role, false refusal,
miss and wrong path. Do not claim a successful downstream mechanism
if any role or verb scores under 80 percent, the F602 row floor.

Require at least 50 percent complete pairs per family for a useful
prototype, 95 percent correct missing and conflict decisions in each
group and at most 5 percent false refusals on valid questions.
Report the first failed step, harm and recovery, exact answers with
wrong evidence, and discordant pairs. Require the lower endpoint of a
paired 95 percent bootstrap interval above zero to claim more complete
answers than English. Resample 64 whole pairs 5,000 times at seed
6030 within each family. Otherwise report uncertainty or a loss.
Interpret the comparison as role decomposition versus a specific direct
prompt. It cannot establish autonomous reasoning or an advantage over
a parser. Replay the predictions and audit from raw records separately.
