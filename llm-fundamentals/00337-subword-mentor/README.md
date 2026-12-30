# F337 · What should the missing branch look like?

**Complete · Both arms missed the joint gate**
· [Plan](../tasks/00325-subword-mentor.md) · [Runner](../dev/subword_mentor.py)
· [Fixed teacher](../dev/mentor_teacher.py) · [Gates](../dev/mentor_probe.py)
· [Tests](../dev/test_subword_mentor.py) · [Recount](../dev/audit337.py)

**Changing the target improved different-word search. Imitating a visible
passage did better than predicting a missing one.** The model taught to
anticipate its neighbor reached 16.41% and 23.70% on two eight-choice
panels. Giving the target for its own passage instead reached 20.70%
and 30.34%. Neither reached 25% on both panels.

## A teacher with a different skill

Keep [F327](../00327-subword-sibling/README.md)'s tree, updates, noisy
copying exercise, learning rates and 8,192 batches. Change which 512
numbers the prediction head tries to forecast. [F326](../00326-subword-lexicon/README.md)'s
frozen Adjacent teacher learned that passages go together by reading
unordered subword embeddings. Take its scores before turning them into
a small set of IDs. Standardize and normalize like the earlier teacher.
Use a displaced target from another record as a control. The new teacher
has 1,355,536 parameters and its own earlier training cost. The category
labels and target passage never reach the live search key.

## Read the same passages

| Objective | F313 | F328 | Top-ten precision | Current 64 exact | Hidden neighbor |
|---|---:|---:|---:|---:|---:|
| F327 Copy | 12.50% | 13.41% | 8.76% | 95.70% | 12.17% |
| F327 Sibling | 12.63% | 11.33% | 10.99% | 94.14% | 11.50% |
| Displaced | 11.20% | 11.20% | 10.08% | 95.70% | 12.51% |
| Neighbor | 16.41% | 23.70% | 21.28% | 93.55% | 46.20% |
| Visible | 20.70% | 30.34% | 27.33% | 90.67% | 50.20% |

F313 and F328 require matching another word in the same category.
Each successful selection also recovered its 16 original subwords.
Top-ten precision uses F328's 372 eligible alternatives per query.
The last column always ranks the correct neighbor in the new frozen
teacher's space, among eight choices. Only Neighbor was trained to
make that prediction. F327 Sibling was trained on a different space
and still scored 39.49% there. The very different rankings across
spaces make a single forecast score hard to interpret.

Neighbor's search improved over Sibling by 3.78 points [0.39, 7.16]
and 12.37 [7.81, 16.93] with paired gallery intervals. With the
noun neutralized Neighbor still achieved 14.06% and 17.71%.
Visible lost 5.03 points of fresh exact copying against Copy, narrowly
missing the five-point limit. **None of the five live readers recovered
one complete root written before adaptation.** These results concern
new messages, one training stream and these two open panels.

## Reproduction

Use `ab89a206`, the 3090 and the archived F257, F313, F314, F326,
F327 and F328 folders. From this directory with an empty `OUT`, run
`make test preflight`, then `make run verify`. Setup matched all top-16
memberships in the admission sample and the F326 gallery. The largest
absolute teacher-score difference from CPU was 0.00000239. F327's
original controls replayed before training. Artifacts reside under
`~/data/research/llm-fundamentals/exp_00337/`.
Replay from all three saved weights matched exactly. The independent
CPU audit verified teacher, schedule, outputs and paired comparisons.
