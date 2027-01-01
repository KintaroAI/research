# F605 · Does labeling the two sides of each handover help?

## Decision

F604 found two failures. Even with correct addresses supplied, Qwen
answered 180/512 questions about the original owner and 22/512 about
the intermediate owner. Hold retrieval fixed. Can the same frozen
reader use explicit time labels? Test presentation alone before
altering the search policy. No training or closed data.

## Comparisons

Use all F604 pilot and main cases, exactly the same journal snapshots,
item keys, supplied addresses, question strings and final instruction.
Compare the F604 sentences with labeling both names for the same box
as owner before and owner after the numbered round. Preserve missing
fields, conflicts and the rest of the context. No truth-based repair.
Evaluate the same prompt under two controls. Reverse the order of
the two labeled lines in each transfer without changing their meaning.
Then exchange just the names under those labels, preserving the
bag of words. The latter intervention asks whether a response follows
a changed fact. Score it on single-round questions with distinct,
nonempty stored names. For the middle, focus on whether reversing
line order or swapping the roles changes performance. Broken chains
are not a unique new correct middle owner. Do not use city accuracy
to infer the ability to choose the owner, since the oracle supplies
the city observation. Include missing and contradictory evidence.
Confirm that re-running the original arm recovers the F604 predictions.
Use independent unpadded first-token decisions. A tie is a miss.

## Gates

Require the original prompt, facts, time, question and labels to
match the F604 inputs. Check that a literal reader recovers every
intact before and after field from both line orders. A field swap
must reverse every eligible single-transfer answer. Reject damaged
facts, answers and incomplete panels. Count each kind, both names
per transfer and each order separately. Require deterministic
agreement with F604's supplied answers on the disjoint pilot and
main data. Stop on an interface failure. The measured outcome is
the frozen language model's interpretation of the representation.

Primary outcome is the number of valid answers correct. Require
at least 80% on each valid question type under both displayed orders,
95% Unknown per adverse group and under 5% Unknown on valid cases,
following F604. Require at least 80% of the eligible initial and
current questions to follow both the stored name and its reversal.
Report a partial result if improving but missing any floor. Compare
accuracy and complete 16-answer pairs against the F604 sentences,
show individual gains and harms. Resample the same 64 matched
situations with both verb families together, 5,000 draws at seed 6050.
Require a positive lower bound of the paired 95% interval for a gain.
One RTX 3090, frozen Qwen, one pilot and comparison with independent
replay and audit. Charge all calls and input positions.
