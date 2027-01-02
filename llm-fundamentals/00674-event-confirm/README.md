# F674 · Can we trust the twelve-byte event on fresh examples?

**Confirmed on reserved pairs** · 2 January 2027 · **Source** `exp/00674` (code `886a4eb1`) · [Plan](../tasks/00662-event-confirm.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does the F673 whole-clause decision retain all 18 fidelity checks on untouched pairs with both the original and independently refitted pointers?

Reserve all 80 unordered actor pairs at circular distances 14–16. Use only the original F668 training set for gradients and margin calibration. Verify saved F672 controls, copy the F673 Bound decision exactly, and compare the original fits to new fits with seed 674. No threshold adjustment or choice of checkpoint.

## Confirmation

Repeat F672 only for the two contextual sources with seed 674, 2,000 updates each and a reading at 500, using the same frozen feature sources. Regenerate filler backgrounds for the reserved test with seed 674. Both original and fresh combinations must pass every fixed [campaign check](../../EVENT_SUMMARIES.md). Count individual fields, four-way success, location and literal source, repeated errors and matching as before. Check per-role control permutations and every message against a flat reduction. Keep original single-reader outputs as controls. Also test 12 more names in isolation. Use Jake, Sophie, Nancy, Nina, Paul, Alice, Alex, Henry, David, Jenny, George and Molly after verifying both tokenizers. Report the fresh fit separately.

## Boundary diagnostics, excluded from the primary gate

With the fresh fit, add three tests with no changes to the model. First, use the same actors and objects in four new eight-piece renderings. Two have the object as grammatical subject. Second, take the 64-piece examples with the transfer at leaf 3. Advance the window by zero through seven pieces, adding the displaced prefix at the far end as filler, without changing or moving words inside the event. Test if all three roles survive an arbitrary cut. Third, insert a second unambiguous transfer with different people and object into leaf 5. Swap the two event positions. Report the first, second, either and both counts using one stored record, how often the winning identity changes, and a diagnostic two-record ceiling using the two best clauses. As a depth check, add 128 and 256 pieces with only neutral extra leaves. The max merge is associative. Record whether added competitors matter.

Stop early on confirmed performance for a **single, aligned transfer in these templates**. Report any losses on the fresh diagnostics and leave free-form text, several events, learned recursive vector composition and general search open. Stop on leakage, missing controls or a failed upstream gate. Cap at 75 minutes.

## Verdict

**Both fits passed all 18 checks.** At 64 subwords the original combination recovered 81,864 out of 81,920 complete transfers. Training the two small scoring layers again gave 81,856 (99.92%). This is enough to keep this event representation and stop the campaign early. The claim requires a single transfer that fits inside an aligned block. Moving the cut through that transfer can make the task impossible for this writer.

[Compare readers and reverse the event](/home/user/data/research/llm-fundamentals/2027-01-02-events/index.html) · [Move the cut through a sentence](/home/user/data/research/llm-fundamentals/2027-01-02-events/boundaries.html)

## What the writer learns

In each block of eight subwords, a learned linear layer scores every word for three roles using normalized features from each of two frozen encoders. The inputs are the causal TinyStories features from F258 and bidirectional E5 features from F612. The heads have 3 × (256 + 768) = 3,072 fitted coefficients in total. For each role and source, divide by the median margin between the correct word and the best alternative in the short training examples. Average the two sources equally.

Round scores to FP16. For each role take the highest scoring word and store its F257 vocabulary ID as a 16-bit integer alongside its score. Each binary parent copies the entire child with the larger sum of its three scores, taking the left child on ties. The root therefore holds **12 bytes**. This excludes the frozen encoders, vocabulary, work buffers and any other nodes retained. Word origins are saved separately for auditing. The writer receives no question or event location. The root yields its answer directly. The merge is a fixed maximum operation, so this only tests selection of one event. It cannot demonstrate learned recursive composition.

## Separation of evidence

The 32 familiar names give 320 unordered training pairs, 96 development pairs and 80 reserved pairs. The last set crossed eight objects with both directions and eight wordings. Each of the resulting 10,240 clauses occupied every possible block at each length, giving 153,600 primary rows. The positions withheld during training were index 1 at 32 and indices 2 and 5 at 64, counting from zero. Backgrounds were shared within each pair and object. The 12 additional names produced a separate short set. We can establish novelty for these supervised splits only. The encoders had prior language training.

The single-source controls use the original F672 weights. Combined, original uses both with the F673 Bound rule. Combined, refitted starts the two heads again at seed 674, training on the same F668 training split with AdamW at 0.003 for 2,000 updates each. At updates 500 and 2,000 on development passages of length 64, TinyStories alone scored 40.16% and 39.94%. E5 alone scored 91.87% and 92.63%. Only the predetermined final step was tested on the reserved pairs. No selection used those results.

## Results on the supplied node

Exact means all three identities were right. The extra column uses 12 different people in short clauses, with no additional learning. The last two columns count long cases. All inside requires every selected word to come from the actual transfer. Lucky means a correct triple included at least one choice from elsewhere.

| Input | Checks /18 | Exact 8 /10,240 | Exact 64 /81,920 | Extra /8,448 | All inside | Lucky |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories alone | 3 | 9,007 | 32,248 | 6,235 | 32,923 | 1,248 |
| E5 alone | 14 | 9,444 | 75,550 | 7,799 | 81,904 | 0 |
| Combined, original | 18 | 10,233 | 81,864 | 8,214 | 81,920 | 0 |
| Combined, refitted | 18 | 10,232 | 81,856 | 8,189 | 81,920 | 0 |

### Where roles survived

Complete groups require all four role and mention-order variants. Each cell in the next table counts groups, with the short columns first and the withheld long locations last.

| Input | Familiar /1,280 | New verbs /640 | Shifted /640 | Familiar /2,560 | New verbs /1,280 | Shifted /1,280 |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories alone | 1,280 | 640 | 10 | 478 | 239 | 5 |
| E5 alone | 1,280 | 88 | 640 | 2,560 | 175 | 1,280 |
| Combined, original | 1,280 | 633 | 640 | 2,560 | 1,266 | 1,280 |
| Combined, refitted | 1,280 | 633 | 640 | 2,560 | 1,266 | 1,280 |

### Separate matching test

Compare each saved event with two opposite-word-order alternatives, using the number of equal role IDs. Require all four choices to beat their reversals strictly. A match can succeed without an exact triple. Shuffled and reversed refer to the exact answer test at 64.

| Input | Groups 8 /2,560 | Groups 64 /20,480 | Exact 16 /20,480 | Exact 32 /40,960 | Shuffled 64 | Reversed 64 |
|---|---:|---:|---:|---:|---:|---:|
| TinyStories alone | 2,009 | 8,173 | 15,900 | 24,762 | 28 | 35 |
| E5 alone | 2,008 | 16,064 | 18,888 | 37,776 | 54 | 4,899 |
| Combined, original | 2,553 | 20,424 | 20,466 | 40,932 | 55 | 0 |
| Combined, refitted | 2,553 | 20,424 | 20,464 | 40,928 | 55 | 0 |

## Reproducibility across fits

The fresh fit got giver, object and recipient right in 81,896, 81,920 and 81,880 long cases respectively. Compared with the original combination it gained 16, lost 24 and made the same wrong predictions on 40. Every long error for either fit involved “took” and assigned one person twice. The original seven and fresh eight short mistakes recurred in all eight locations. Each placement thus has 10,233 and 10,232 successes respectively. Resampling actor pairs gives a 95% interval of 99.85–99.98% for the fresh fit. This interval conditions on the small vocabulary and templates. Repeated placements are correlated.

The fresh fit solved 20,424/20,480 complete four-way groups at 64. Its separate matching score also reached 20,424 groups. This is a local comparison against controlled reversals. Retrieval from an archive remains untested here. On 12 new names the fresh fit got 8,189/8,448 (96.93%) triples right. Of 259 misses, 21 reversed the actors and 238 repeated a name. The hardest wording was “took” at 804/1,056.

## What breaks when we change the problem?

Only the refitted combination was tested here. The four additional wordings each scored 1,280/1,280, including two with the object as subject. Adding neutral filler to the 64-piece test with the transfer fixed in the fourth block left the score unchanged at 10,232/10,240 at both 128 and 256 pieces. Depth alone adds no compression error to a maximum over complete records. More competitors could still beat the true record.

### Same sentence, different block boundary

Each row starts from the same 10,240 passages. Rotate the passage left by the indicated number of subwords. The event remains intact in the text. Check the offsets of all three words against their actual occurrences in the event, even if the answer text happens to match.

| Shift | Exact answers | Exact from the event | Correct via unrelated words | No block has all three identities |
|---:|---:|---:|---:|---:|
| 0 | 10,232 | 10,232 | 0 | 0 |
| 1 | 8,793 | 8,793 | 0 | 1,277 |
| 2 | 260 | 0 | 260 | 9,936 |
| 3 | 269 | 0 | 269 | 9,880 |
| 4 | 425 | 0 | 425 | 9,773 |
| 5 | 151 | 0 | 151 | 10,088 |
| 6 | 1,280 | 1,280 | 0 | 8,960 |
| 7 | 10,012 | 10,012 | 0 | 0 |

Across shifts 2 through 5, **all 1,105 apparent successes borrowed at least one matching word from the background**. Across all seven nonzero shifts, 49,914/71,680 passages had no block with all three identities even allowing repeats. Within-block scoring alone cannot remove that limit.

### Two transfers

With disjoint actors and objects in the fourth and sixth blocks, one record recovered the first event 5,710 times and the second 4,530 times. After swapping their positions those counts were 4,535 and 5,705. Each time the winner was one complete event, so recall over the two events was 50% and both were recovered together in 0/10,240. Only five winners changed identity when order reversed, exactly the five tied scores. Rerunning the aligned single-transfer subset in another batch changed one or more stored strengths in 1,611/10,240 records by at most 0.001953125. All selected IDs and source positions stayed identical. Exact ties can depend on numerical precision.

Keeping the two strongest block proposals in a flat diagnostic recovered **both** events in 10,224/10,240 cases (99.84%) in either order. This costs 24 bytes. A tree that stores two records per parent, handles duplicates and chooses an answer to a query still needs testing.

## Verification and reproduction

A preliminary check pointed to “big” instead of the object after it in the new adjective template. The literal-word test stopped the run. We corrected the reference offset before admission and kept `check674-initial.log`. The successful preflight reproduced all 2,048 sampled F673 records byte for byte and checked disjoint pairs, parsed ground truth, reversed labels, tokenizer compatibility and the two-event ceiling. We verified the original checkpoint hashes and cached features, reloaded the refitted heads, regenerated the predictions, compared tree merges to a flat reduction and independently recounted the split, role, location and occurrence checks. The topic tests passed before and after. Archived files were verified against checksums.

Run `make all OUT=/fresh/confirm` in this directory with a new output path and the F257, F258, F612, F668, F672 and F673 artifacts. See the [Makefile](Makefile) for overrides. The original used local mirrors, `make check`, lab admission under `events674`, then `make fit audit` on one RTX 3090. Under the [archive](/home/user/data/research/llm-fundamentals/exp_00674/001_confirm/), `local` and `e5` hold original single-source controls, `local_context` and `e5_context` hold new checkpoints, and `original` and `fresh` hold the combined predictions. With the campaign archives in place, `make gallery` builds both offline pages.

**Proposed next test.** Compare sentence-aware boundaries, fixed cuts and overlapping blocks at matched work. Keep the single-event payload fixed. Test all offsets and score the actual source words. Only then change capacity or add another type of summary. The reserved pairs are now evidence and should no longer serve as a fresh confirmation set.
