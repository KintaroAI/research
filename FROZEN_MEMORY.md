# Can a frozen language model use two compressed memories?

**31 December 2026.** [Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier retrieval study](RETRIEVAL_STUDY.md)

Put two independent records into one context, then ask a new question.
Start by checking the original reader and the representation. Keep
correct addresses supplied until this works. A useful change in either
record should change the answer. Hold out entire object and person
pairs. Do not assume a smaller context saves storage or that selecting
among two answers amounts to a general reasoning ability.

## Findings

### [F590](llm-fundamentals/00590-memory-reader/README.md) · Qualify the two-record reader

Inverse English solved 88/128 complete scenes. Direct English solved 65/128 and missed the row floor. Compact text solved 87/128. Both records are supplied and names are scored as a pair. Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order.

### [F591](llm-fundamentals/00591-memory-bridge/README.md) · Fit an independent adapter on answer supervision

Both adapters solved 0/128 complete scenes after 1,024 updates. One frozen reader, two objectives and one seed leave better interfaces open. Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English.

### [F592](llm-fundamentals/00592-memory-ground/README.md) · Ground four lexical positions independently

A frozen reader solved 76/128 complete scenes from continuous vectors with punctuation. Removing punctuation left 8/128. Compact text solved 87/128. The translation targets specify roles and words. The 37 positions equal compact text in length. Separate usable content from similarity. Both original and mapped vectors failed every reordered cosine comparison.

### [F593](llm-fundamentals/00593-memory-transfer/README.md) · Reuse the exact message across questions

The same vectors solved 26/128 scenes in reverse versus 94 with English. Changing both verbs left 0/128 forward scenes versus 84 with English. Neither alignment nor the product key transferred across all wording changes. Check both directions, then separately rephrase each source. Comparing both alignments solved all 246 pure reordering pairs after lexical mapping.

### [F594](llm-fundamentals/00594-memory-objective/README.md) · Compare three signals for choosing words

Teaching the word roles solved 88/128 scenes with changed verbs. Answer labels and teacher probabilities each solved zero. The positive control supplies the desired words and uses a fixed reader scaffold. Only one fit per objective. Keep substitution, order and reverse questions separate. Supervised lexical slots passed every paired lookup but only 24/128 reverse scenes.
