# Permanent associative memory evaluation · infrastructure

**1 January 2027** · [F610](../00610-memory-pickup/README.md) · [Notebook](../../CONTINUOUS_MEMORY.md)

Build a repeatable open diagnostic for the existing notebook and future readers. Does a
change find the right evidence under interference, and does the answer follow that evidence?
A weak candidate list can make a good reader look useless. A correct guess can hide a bad list.

* Keep the user-approved scope to suite construction and validation within two hours.
  CPU suite plus a tiny optional GPU 0 reader interface check on open examples. No training or closed exam. Use local generated open fixtures and opt-in public
  dataset adapters. Keep raw data and runs outside Git. This is a software acceptance
  test, with no scientific model selection or leaderboard submission.
* Cover multiple random key associations, cues with little wording in common, evolving
  conversational facts, linked evidence and constraints left implicit after interruptions.
  Separate local probes, public dataset adaptations and any official protocols.
* Feed a fresh system only past observations and the current question. Score the
  ranked source list before seeing labels. Report complete support at a fixed depth,
  partial recall, answer quality where available, abstentions, latency and storage.
  Keep each family and archive size separate. Compare a real notebook with a simple
  reference on identical inputs. No hidden source hints or derived metadata.
* Acceptance requires all five local families populated and reproducible, perfect
  gold-path scoring where defined and sensitivity to damaged evidence. Reject
  future or malformed citations. Test the notebook on obvious keys, changed facts,
  missing evidence and linked chains. Stop on a broken interface, absent required
  subgroup, leaked labels or an invalid control. Mark unavailable real inputs and
  unscored judgments explicitly. Require a clean-checkout rehearsal by another agent.
* Publish a stable command, input contract, adapter tests, guide and handoff.
  Any claim about generalization or improvements requires a separate planned study.

## F611 · Qualification run for the permanent reference

After schema checks and the two-case adapter rehearsals, establish a reproducible
reference across all public inputs. This is a development baseline. Include the
inspected cases and do not fit a method. Run only after verifying all input
digests, oracle and damaged controls and required group counts. Stop for
unexpected counts or leakage. Record results for each diagnostic independently.

The primary measurement is the fraction of answerable queries with every annotated
source in the first four distinct records. Higher is better. The comparison is
descriptive. Expect the existing global word and pair index to recover exact
bindings and miss some indirect or multi-record targets. Measure first hit,
any hit, recall, required records over budget, latency, returned text and files.
Pair each system with recent and uniform random controls (seed 610) on the same
histories. Give all methods exactly the current question as cue. No Qwen ranking
or hints. Use the binding copy reader for a separate readout check. Run the
generated set with seed 610 at 16, 256 and 4096 records. Report archive length
separately from the visible prefix. The public releases are the pinned NoLiMa
adaptation, LongMemEval S, MuSiQue-Ans dev and LoCoMo-Plus Cognitive. Compare
16 and 256 lines on paired NoLiMa questions. Derive no scale claim for mixed
lengths. Keep all missing-answer cases and report labeled abstentions separately.
This is an instrument check. No winner threshold or model selection.

A pre-run review found a shared verb and a constant four-hop answer in the
synthetic fixtures. Fix those and use parallel competing chains. The reviewer
also counted overlap on public data. Record whether every required source has
an indexable word in the question, using the notebook's actual chunk and term
limits. This is an explanatory diagnostic, computed only after prediction.
No changes to the retrieval system or primary score.

## Post-audit control for NoLiMa

Do not interpret the difference between sizes in the first panel. Inspection
found that unrelated host words could retrieve the required line. Preserve
that result. Before recommending a length test add `nolima-fixed`. Keep each
inserted sentence in a single record with no other text. Freeze the entire
16-record prefix in the corresponding 256-record case and preserve all
questions and answer names. Verify those equalities, then rerun just this
panel with identical methods, seed and depth. A missing lexical link should
prevent the notebook finding these isolated records at either size. Any
lexical recovery of a record without indexed overlap fails the check.
This control was added after seeing the data. A length claim would still
need a reader and retriever that succeed at short range and a control for
a unique-looking inserted record.
