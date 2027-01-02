# F643 · Can four slots answer a question phrased differently?

F630 aligned all 192 held-out reversal directions but got both roles right on only 5/512 events, with zero complete panels. Keep its fresh projection, data, four slots, frozen Qwen2.5-3B-Instruct and optimization. Replace pre-question hidden-state matching with **matching the next-token distribution after a training question**. This supplies task-specific indirect answer supervision. It tests whether usable role information transfers across questions on familiar words and unseen name pairs.

## Fixed prompts and separation

Append one space and “Reply with just the person's name.” to each question, inside the unchanged F627 chat template.

| Use | Earlier owner | Later owner |
|---|---|---|
| Training only for distillation | Who gave the box? | Who received the box? |
| Primary transfer, exact F627 | Who had the box before the transfer? | Who had the box after the transfer? |
| Second transfer | Who owned the box at the start? | Who owned the box at the end? |

Use the archived 2,688 training events. For each event and both training questions, the frozen teacher reads START, eight original IDs including period-newline 624, question and END. Use only the distribution at the final position. Never append an answer. Keep all teacher mistakes, ties and uncertain rows. No labels, actor masks, filtering, word targets or evaluation continuations enter fitting. Gold is for external qualification and scoring only.

Cache the 5,376 detached final normalized states [2688,2,2048] in BF16 (21 MiB), then apply the frozen output head at each sampled row. Verify full-logit equality to direct IDs and embedded prompts on a full batch per role, including cache reload. Check complete token concatenation and equal lengths within each role pair. Hash the archive, targets and prompt IDs. Verify F627's disjoint splits of 84/9/24 observed name pairs.

## One controlled comparison

Use `prefix_model.fresh`, `compose` and `prefix_fit.schedule` unchanged. Compute four slots from one E5 vector before appending any question. Each update has eight independent pair-color draws crossed with both actor orders and both verbs. Assign role (step + group position) mod 2 to all four events in a draw. This balances every verb × order × role cell at four rows per update. Report coverage of distinct training requests. Both fits start from the same seed-630 weights with fresh AdamW .0003, decay .01, clipping at one, 1,024 updates of 32. Final step only.

Use float32 full-vocabulary forward KL at temperature one. For teacher probabilities p, set q = (p + p_partner)/2. Intact uses self as partner. Damaged uses the actor reversal with identical verb, color and question (archive index XOR 2, adjacent batch offset XOR 1 after F630 ordering). Average KL(q || student) over rows. This removes directed supervision while preserving the pair, teacher marginals and compute. Log KL to the **intact** target and unrestricted teacher agreement in both arms.

## Before full fitting

* Replay F627 text, empty and transcription on the original template. Qualify the training wording on train and all three forms on the 16 pilot panels. Apply F627 floors per form, with ≥85% text rows, ≥75% per role and verb, ≥70% reversal pairs, ≥50% complete panels, empty ≤50% rows and zero panels. Verify reversed addresses and tie rejection. Recheck at evaluation. A failed secondary form blocks that claim only. No prompt substitution.
* Check near-zero KL on identical logits, positive aggregate loss under reversal, and invariant damaged targets and gradients when teacher partners exchange places. Check nonzero finite projection gradients and frozen reader versions.
* Disposable intact probe on F630’s eight training pair-color draws from distinct name pairs, 128 updates alternating role assignments. Evaluate all 64 training requests before and after. Require lower KL, ≥48/64 exact untied teacher matches, ≥9/16 per role × verb cell and at least one complete teacher-matched panel. Report actual owner scores too. Discard and restart. Failed prerequisites stop the main fit as inconclusive.

## Decision and diagnosis

On each qualified transfer form separately score the same 1,024 unrestricted decisions, ties wrong, 128 eight-way panels, 96 distinct panels, 768 distinct requests. Reuse each of the 384 prefixes across all forms. Include text, F627 transcription, empty, initial, F630 intact, new intact and damaged. Intervene on the intact address with reversal, fixed order and unrelated pair. Audit exact prompt/address substitutions and reload top two logits and IDs.

Primary passes with ≥717 correct rows, ≥60 of the same 119 text-success panels retained, and positive lower 95% paired panel bounds against damaged, fixed, unrelated and F630 intact. Resample the 24 unordered pair clusters 20,000 times, seed 630. Apply the same rule using half the corresponding text successes on the second wording for replication. Never pool forms. Report gains/losses, both-role and both-order pairs, all four verb × role cells, ties and out-of-pair replies. After freezing, repeat training wording on held-out pairs as a diagnostic. Success there alone suggests wording dependence. Check training agreement separately to distinguish failure to learn from failure to transfer. Reuse F630’s sign diagnostic on the original pre-question states after fitting and report direction magnitude alongside answer scores.

One 3090, one-hour cap. At an estimated 26 student positions, each arm processes 851,968 positions (~7.5 min by linear scaling from F630, unverified). Count teacher, probe, fits and replay separately. Only the two new fits match compute. F627 is a longer transcription reference. Supplied address, one seed, reused open test, no city task or closed exam. No storage or speed claim.

Primary and training prompt qualification is mandatory. A secondary pilot
can be ineligible independently. Use the same gate again on test data
before evaluating a compressed readout. Record missing claims. If an
essential prerequisite fails, stop the main study and publish the
diagnostic. No access to the closed exam. [F630](../00630-e5-prefix/README.md)
supplies the projection and fixed baseline. Use the original [F627](../00627-e5-reader/README.md)
readout and split without further fitting or prompt selection.
